# P86 Yatzy: the dashboard as a static web page

The whole dashboard runs in the visitor's browser: the engine is compiled to WebAssembly and runs in background
workers, using up to four cores. GitHub Pages hosts it for free, with no server to maintain. The first visit downloads
about 45 MB of tables, which the browser keeps for later visits. Other scorings download when someone selects them.

Compared with the local dashboard:

- **Simulations** are capped at 2,000 games (and 2,000 matches), and run on the visitor's computer.
- **Everything is public:** GitHub Pages sites on free accounts can be opened by anyone who has the link. There is no password.

## 1. Build the site (on your computer)

In your dashboard folder, after unpacking this update:

```
python build.py
python tools/build_web.py
```

- `build.py` rebuilds the local engine, which now includes the table packer.
- `build_web.py` packs the column tables of every scoring into the compact browser format, about 1–2 minutes each.
  It also copies the networks, renders the strategy guide and puts everything into `site/`.
- To pack only your rules, use `python tools/build_web.py --only-first`. The other scorings then won't be offered on
  the web page.

Optional: preview the page with the engine on your computer before publishing.

```
python tools/preview.py --native
```

Then open http://localhost:8687/?native.

## 2. Put it on GitHub (once)

1. **Create the repository:** on github.com, create a new **public** repository, for example `p86-yatzy`, without a
   README.
2. **Push the site:** in Git Bash, in the `site` folder:

   ```bash
   git init -b main
   git add .
   git commit -m "P86 Yatzy dashboard"
   git remote add origin https://github.com/YOUR-NAME/p86-yatzy.git
   git push -u origin main
   ```

3. **Turn on Pages:** in the repository, go to **Settings → Pages**, and under **Build and deployment → Source**, choose
   **GitHub Actions**.
4. **Start the build:** go to the **Actions** tab, choose **Build and publish**, then **Run workflow**. Later pushes start
   it by themselves. It compiles the engine to WebAssembly and publishes the page in 2–4 minutes.

The page is then at `https://YOUR-NAME.github.io/p86-yatzy/`, next to your existing GitHub page.

## Updating

After changing a model, the strategy guide or the code, run `python tools/build_web.py` again. Then, in `site`:

```bash
git add .
git commit -m "Update"
git push
```

## If something goes wrong

| Symptom | What to do |
|---|---|
| The workflow fails (red cross in Actions) | Open the failed run, copy the error lines and send them to me |
| "The engine (engine.wasm) is missing" | The workflow hasn't run yet, or failed: check the Actions tab |
| Loading never finishes on a phone | Phones may run out of memory: the tables need about 160 MB per engine worker |
| Simulations are slow | They run on the visitor's computer; use 500–1,000 games, or a computer with more cores |

## What's in `site/`

| Path | Content |
|---|---|
| `web/index.html`, `web/p86web.js` | The page, and the code that runs the engine in the browser |
| `web/engine-worker.js` | Runs the engine in a background worker |
| `web/data/` | Networks, settings and the packed column tables |
| `web/reports/` | The strategy guide as HTML |
| `cpp/` | The engine source, compiled by the workflow |
| `.github/workflows/deploy.yml` | The workflow: compiles `engine.wasm` and publishes `web/` |
