from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import time
import random
from typing import List, Dict, Optional
from config import SCRAPER_CONFIG

# Mapa de estrellas Unicode → float (confirmado con HTML real de Letterboxd)
STAR_MAP = {
    '½': 0.5, '★': 1.0, '★½': 1.5, '★★': 2.0, '★★½': 2.5,
    '★★★': 3.0, '★★★½': 3.5, '★★★★': 4.0, '★★★★½': 4.5, '★★★★★': 5.0
}

# Rutas del sitio que no son nombres de usuario
NOT_USERNAMES = {
    'members', 'films', 'lists', 'journal', 'people', 'search',
    'settings', 's', 'activity', 'signin', 'tags', 'watchlist',
    'following', 'followers', 'reviews', 'diary', 'likes', 'network',
    'static', 'ajax', 'api', 'rss', 'film', 'actor', 'director',
}


class LetterboxdScraper:
    def __init__(self):
        self.playwright = sync_playwright().start()
        self.browser = self.playwright.chromium.launch(
            headless=False,
            args=["--disable-blink-features=AutomationControlled", "--disable-infobars", "--no-sandbox"]
        )
        self.context = self.browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            viewport={"width": 1280, "height": 720}
        )
        self.context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
        )
        self.page = self.context.new_page()
        self.base_url = SCRAPER_CONFIG["BASE_URL"]
        self.requests_made = 0

    def close(self):
        try:
            if hasattr(self, 'page') and self.page: self.page.close()
            if hasattr(self, 'context') and self.context: self.context.close()
            if hasattr(self, 'browser') and self.browser: self.browser.close()
            if hasattr(self, 'playwright') and self.playwright: self.playwright.stop()
            time.sleep(1)
        except:
            pass

    def _ethical_sleep(self):
        time.sleep(random.uniform(SCRAPER_CONFIG["RATE_LIMIT_MIN"], SCRAPER_CONFIG["RATE_LIMIT_MAX"]))
        self.requests_made += 1

    def _safe_get(self, url: str) -> Optional[BeautifulSoup]:
        print(f"    🌐 Navegando a: {url}")
        try:
            self.page.goto(url, wait_until="domcontentloaded", timeout=60000)

            for _ in range(6):
                title = self.page.title().lower()
                if any(kw in title for kw in ["just a moment", "cloudflare", "attention required"]):
                    print("    ⏳ Cloudflare detectado, esperando 10s...")
                    time.sleep(10)
                else:
                    break

            self.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            try:
                self.page.wait_for_selector('article.production-viewing, .film-poster, .avatar', timeout=7000)
            except Exception:
                pass
            time.sleep(2)

            soup = BeautifulSoup(self.page.content(), 'html.parser')
            soup.final_url = self.page.url
            return soup
        except Exception as e:
            print(f"    ⚠️  Error de conexión: {e}")
            return None

    # ──────────────────────────────────────────────────────────────────────
    def get_top_reviewers(self, limit: int) -> List[Dict]:
        """
        Obtiene los top reviewers de /members/popular/this/all-time/

        Estructura HTML real confirmada (letterboxdpy v6.4.1):
          <table class="member-table">
            <tr>
              <td><a class="avatar -a40" href="/username/">...</a></td>
              ...
            </tr>
          </table>

        30 miembros por página.
        Techo máximo: ceil(limit / 30) + 2 páginas de margen.
        """
        MEMBERS_PER_PAGE = 30
        reviewers = []
        page = 1
        # Techo duro: no iterar más páginas de las necesarias.
        # limit=300 → necesita 10 páginas; ponemos +5 de margen por si alguna falla.
        import math
        MAX_PAGES = math.ceil(limit / MEMBERS_PER_PAGE) + 5

        while len(reviewers) < limit and page <= MAX_PAGES:
            url = f"{self.base_url}/members/popular/this/all-time/page/{page}/"
            soup = self._safe_get(url)
            if not soup:
                break

            # Selector exacto: <table class="member-table"> → <a class="avatar -a40">
            tables = soup.find_all('table', {'class': 'member-table'})
            if not tables:
                print(f"    ⚠️  No se encontró 'member-table' en página {page}. Deteniendo.")
                break

            avatars = tables[0].find_all('a', {'class': 'avatar -a40'})
            print(f"    👥 Página {page}: {len(avatars)} avatares encontrados")

            if not avatars:
                print(f"    🛑 Sin avatares en página {page}. Fin de la lista.")
                break

            found_this_page = 0
            for avatar in avatars:
                if len(reviewers) >= limit:
                    break
                href = avatar.get('href', '')
                # href es exactamente "/username/" → strip('/') da "username"
                username = href.strip('/')
                if not username or username in NOT_USERNAMES:
                    continue
                if any(r['username'] == username for r in reviewers):
                    continue
                reviewers.append({
                    "username": username,
                    "profile_url": f"{self.base_url}/{username}/"
                })
                found_this_page += 1

            print(f"    ✅ Página {page}: {found_this_page} usuarios nuevos (total: {len(reviewers)})")

            # Si la página tiene menos de 30 avatares, es la última
            if len(avatars) < MEMBERS_PER_PAGE:
                print(f"    🏁 Última página detectada ({len(avatars)} < {MEMBERS_PER_PAGE}).")
                break

            page += 1
            self._ethical_sleep()

        print(f"  ✅ Recolectados {len(reviewers)} reviewers en {page} página(s).")
        return reviewers

    # ──────────────────────────────────────────────────────────────────────
    def get_user_stats(self, username: str) -> Dict:
        soup = self._safe_get(f"{self.base_url}/{username}/")
        stats = {}
        if not soup:
            return stats
        for a in soup.select('ul.stats a'):
            href = a.get('href', '')
            val_tag = a.select_one('.value')
            if not val_tag:
                continue
            try:
                val = int(val_tag.text.strip().replace(',', '').replace('.', ''))
            except ValueError:
                continue
            if href.endswith('/films/'):
                stats['total_films'] = val
            elif '/reviews/' in href:
                stats['total_reviews'] = val
        print(f"    📊 Stats de @{username}: {stats}")
        return stats

    # ──────────────────────────────────────────────────────────────────────
    def _parse_stars(self, article) -> Optional[float]:
        span = article.select_one('span.inline-rating')
        if not span:
            return None
        return STAR_MAP.get(span.text.strip())

    def _parse_review_article(self, article) -> Optional[Dict]:
        """
        Selectores confirmados inspeccionando el HTML real de Letterboxd:
          [data-item-slug]     → slug de la película
          [data-target-link]   → ruta relativa
          h2.primaryname a     → título sin año
          span.releasedate a   → año
          span.inline-rating   → estrellas Unicode
          .js-review-body p    → texto del review
          time[datetime]       → fecha ISO
        """
        try:
            review_data = {}

            # Película
            react = article.select_one('[data-item-slug]')
            if react:
                review_data['movie_slug'] = react.get('data-item-slug', '').strip()
                target = react.get('data-target-link', '')
                review_data['movie_url'] = self.base_url + target if target else ''
            else:
                review_data['movie_slug'] = ''
                review_data['movie_url'] = ''

            title_tag = article.select_one('h2.primaryname a')
            if title_tag:
                review_data['movie_title'] = title_tag.text.strip()
            elif react:
                review_data['movie_title'] = react.get('data-item-name', '').strip()
            else:
                return None

            if not review_data.get('movie_title'):
                return None

            # Año
            year_tag = article.select_one('span.releasedate a')
            review_data['movie_year'] = year_tag.text.strip() if year_tag else None

            # Rating
            review_data['rating'] = self._parse_stars(article)

            # Texto
            body = article.select_one('.js-review-body')
            if body:
                paragraphs = [p.get_text(strip=True) for p in body.find_all('p') if p.get_text(strip=True)]
                review_data['review_text'] = '\n'.join(paragraphs) if paragraphs else body.get_text(separator=' ', strip=True)
            else:
                review_data['review_text'] = None

            # Fecha
            time_tag = article.select_one('time')
            review_data['review_date'] = time_tag.get('datetime') or time_tag.text.strip() if time_tag else None

            review_data['likes'] = 0

            estrellas = f"({review_data['rating']} ⭐)" if review_data['rating'] else "(Sin rating)"
            texto_corto = (review_data['review_text'][:60] + "...") if review_data['review_text'] else "Sin texto"
            print(f"      🎬 {review_data['movie_title']} {estrellas} → {texto_corto}")

            return review_data

        except Exception as e:
            print(f"      ⚠️  Error parseando article: {e}")
            return None

    # ──────────────────────────────────────────────────────────────────────
    def get_user_reviews(self, username: str, max_reviews: int) -> List[Dict]:
        reviews = []
        page = 1
        # Límite duro de páginas por usuario: 12 reviews/pág → 500 págs = 6000 reviews.
        # Con max_reviews=10000 se necesitarían ~834 páginas; ponemos un techo razonable.
        MAX_PAGES_PER_USER = 700
        consecutive_redirect = 0  # detectar si el sitio redirige en bucle

        print(f"  📖 Obteniendo reviews de @{username}...")

        while len(reviews) < max_reviews and page <= MAX_PAGES_PER_USER:
            url = f"{self.base_url}/{username}/reviews/page/{page}/"
            soup = self._safe_get(url)
            if not soup:
                break

            # Detectar redirect: si la URL final ya no contiene el username
            # significa que Letterboxd nos mandó al inicio (o a login).
            final_url = getattr(soup, 'final_url', url)
            if username not in final_url:
                consecutive_redirect += 1
                print(f"    ⚠️  Redirect detectado (pág. {page}): {final_url}")
                if consecutive_redirect >= 2:
                    print(f"    🛑 Redirect persistente. Abortando reviews de @{username}.")
                    break
                # Un solo redirect puede ser transitorio; intentar la siguiente
                page += 1
                self._ethical_sleep()
                continue
            else:
                consecutive_redirect = 0

            articles = soup.select('article.production-viewing')
            print(f"    ℹ️  Reviews en página {page}: {len(articles)}")

            if not articles:
                titulo = soup.title.text.strip() if soup.title else "Desconocido"
                print(f"    🕵️  Título: '{titulo}' | URL: {final_url}")
                break

            parsed_this_page = 0
            for art in articles:
                if len(reviews) >= max_reviews:
                    break
                parsed = self._parse_review_article(art)
                if parsed:
                    reviews.append(parsed)
                    parsed_this_page += 1

            # Letterboxd muestra 12 reviews por página (a veces menos en la última).
            # Si hay menos de 12 artículos, es la última página real.
            if len(articles) < 12:
                print(f"    ✅ Última página detectada (pág. {page}, {len(articles)} artículos).")
                break

            # Si el parser no extrajo nada de una página con artículos,
            # puede ser un cambio de estructura. Detener para evitar loop.
            if parsed_this_page == 0:
                print(f"    ⚠️  Página {page} tenía {len(articles)} artículos pero ninguno parseó. "
                      f"Posible cambio de estructura. Deteniendo.")
                break

            page += 1
            self._ethical_sleep()

        print(f"  ✅ Total reviews de @{username}: {len(reviews)}")
        return reviews

    # ──────────────────────────────────────────────────────────────────────
    def get_user_watched_films(self, username: str, max_films: int) -> List[Dict]:
        """
        Scrappea la lista completa de películas vistas desde /{username}/films/
        Letterboxd muestra 72 pósters por página (renderizado por JS via Playwright).

        Estructura HTML real confirmada (Junio 2026):
          <ul class="poster-list">
            <li class="poster-container">
              <div class="film-poster" data-film-slug="amour" data-film-name="Amour"
                   data-target-link="/film/amour/">
                <img .../>
              </div>
              <p class="poster-viewingdata">
                <span class="rating">★★★★</span>
                <a href="/kurstboy/film/amour/">Review</a>  ← solo si tiene review
              </p>
            </li>
          </ul>

        Captura TODO: películas con rating sin review, con review, sin rating.
        También extrae el rating desde poster-viewingdata para enriquecer user_seen.
        """
        watched = []
        page    = 1
        MAX_PAGES_PER_USER = 200
        FILMS_PER_PAGE     = 72

        STAR_MAP = {
            "½": 0.5, "★": 1.0, "★½": 1.5, "★★": 2.0, "★★½": 2.5,
            "★★★": 3.0, "★★★½": 3.5, "★★★★": 4.0, "★★★★½": 4.5, "★★★★★": 5.0
        }

        print(f"  Obteniendo películas vistas de @{username}...")

        while len(watched) < max_films and page <= MAX_PAGES_PER_USER:
            url  = f"{self.base_url}/{username}/films/page/{page}/"
            soup = self._safe_get(url)
            if not soup:
                break

            final_url = getattr(soup, "final_url", url)
            if username not in final_url:
                print(f"    Redirect inesperado (pág {page}): {final_url}. Deteniendo.")
                break

            # ── Selectores confirmados contra HTML real (Junio 2026) ──────
            # Estructura: ul.poster-list > div.film-poster[data-film-slug]
            # El rating está en un span.rating dentro del mismo div o en
            # el elemento siguiente (.poster-viewingdata)
            # Selector confirmado con HTML real de Playwright (Junio 2026):
            # Los datos están en div.react-component[data-item-slug], NO en div.film-poster
            # Estructura: div.react-component > div.film-poster (solo visual, sin datos)
            components = soup.select("div.react-component[data-item-slug]")

            if not components:
                all_cls = {c for tag in soup.find_all(True) for c in (tag.get("class") or [])}
                film_cls = sorted(c for c in all_cls if "film" in c or "poster" in c)
                print(f"    ⚠️  Sin pósters en pág {page}.")
                print(f"    Clases encontradas con 'film/poster': {film_cls[:15]}")
                print(f"    Título de la página: {soup.title.text if soup.title else 'N/A'}")
                break

            added_this_page = 0
            for comp in components:
                if len(watched) >= max_films:
                    break

                slug  = (comp.get("data-item-slug") or "").strip()
                title = (comp.get("data-item-name") or "").strip()
                link  = (comp.get("data-item-link") or "").strip()

                # Limpiar año del título si viene incluido: "Amour (2012)" → "Amour"
                import re as _re
                title_clean = _re.sub(r"\s*\(\d{4}\)$", "", title).strip()

                # Extraer año del nombre completo
                year_match = _re.search(r"\((\d{4})\)$", title)
                year = year_match.group(1) if year_match else None

                if not slug and not title:
                    continue

                # Rating: buscar span.rating dentro del componente o en sus hermanos
                rating = None
                rating_span = comp.select_one("span.rating")
                if not rating_span:
                    # Buscar en el li contenedor si existe
                    parent = comp.parent
                    if parent:
                        rating_span = parent.select_one("span.rating")
                if rating_span:
                    rating = STAR_MAP.get(rating_span.get_text(strip=True))

                watched.append({
                    "movie_title": title_clean,
                    "movie_year":  year,
                    "movie_slug":  slug,
                    "movie_url":   self.base_url + link if link else "",
                    "rating":      rating,
                })
                added_this_page += 1

            print(f"    Pág {page}: +{added_this_page} films (total: {len(watched)})")

            if len(components) < FILMS_PER_PAGE:
                print(f"    Última página (pág {page}, {len(components)} pósters).")
                break

            page += 1
            self._ethical_sleep()

        print(f"  Total watched films de @{username}: {len(watched)}")
        return watched

    def get_stats(self) -> Dict:
        return {"requests_made": self.requests_made}