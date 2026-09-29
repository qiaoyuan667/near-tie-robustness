# Project website

The project page is [qiaoyuan-zheng.com/near-tie-robustness](https://qiaoyuan-zheng.com/near-tie-robustness/).
It is a static GitHub Pages site. The account already serves `qiaoyuan-zheng.com`
as its personal Pages domain, so this project is published under that domain's
`/near-tie-robustness/` path. The project does not change the personal site or
its DNS settings.

## Files

- `site/index.html`: page content, canonical URL, citation metadata, and
  Schema.org `WebSite`, `ScholarlyArticle`, and `SoftwareSourceCode` records.
- `site/site-assets/site.css`: responsive page styles.
- `site/site-assets/site.js`: optional copy-to-clipboard buttons. Reading and
  navigation do not depend on JavaScript.
- `site/near-tie-robustness.bib`: downloadable citation. Keep it consistent with
  the BibTeX on the page, `README.md`, and `CITATION.cff`.
- `site/sitemap.xml`: canonical URL and last-modified date. Update the date when
  the page changes materially.

The page reads its figures from `figures/`. They are not duplicated in `site/`:
`make site` copies the PNG renderings from `assets/figures/`, the same files used
by the README. Update a figure there and both surfaces change together.

## Preview and publish

```bash
make site
python -m http.server --directory outputs/site 8000
```

Open <http://localhost:8000/>. `outputs/` is ignored by Git and excluded from the
release audit.

`.github/workflows/pages.yml` runs `make site SITE_DIR=_site` and deploys the
result whenever `site/`, `assets/figures/`, the `Makefile`, or the workflow
changes on `main`; it can also be started manually from the Actions tab. Pages
must use **GitHub Actions** as its source (Settings → Pages). Only the assembled
page is published, not the repository.

## Search

The page has a descriptive title and summary, a canonical URL, citation
metadata, and structured records. It has no `noindex` directive. Robots rules
are read from the host root, `https://qiaoyuan-zheng.com/robots.txt`; a
`robots.txt` under this project path would not control crawling.

To submit the page to Google Search Console, add the URL-prefix property
`https://qiaoyuan-zheng.com/near-tie-robustness/`, verify ownership with the
exact tag or file Google provides, and submit `sitemap.xml`. Publishing the page
does not submit it, and Google decides whether and when it is indexed.
