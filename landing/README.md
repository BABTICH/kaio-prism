# Kaio Prism landing page

The public page for Kaio Prism, a fail-closed retrieval and generation pipeline.

- Live: <https://kaio-prism.vercel.app/>
- Repository: <https://github.com/BABTICH/kaio-prism>
- Reference implementation: <https://github.com/BABTICH/kaio-prism/tree/main/rag-system-export>

## What the page covers

- The three failure modes the architecture addresses
- The five pipeline layers: structure-aware ingestion, hybrid retrieval with RRF, cross-encoder rerank, abstain gate, cited generation with independent verification
- The end-to-end query flow and both refusal points
- Two production deployments, Medosa and Kaioken, with screenshots captured from the live sites
- The reference stack and the current roadmap

## Stack

React 19, Vite 8, lucide-react, and an OGL/WebGL prism in the hero. Styles are plain CSS in `src/App.css` and `src/index.css`.

## Develop

```bash
npm install
npm run dev
```

## Build and check

```bash
npm run build
npm run lint
npm run preview
```

The build writes to `dist/`.

## Deployment

The Vercel project `kaio-prism` deploys this page:

- Root directory: `landing`
- Framework: Vite
- Install command: `npm install`
- Build command: `npm run build`
- Output directory: `dist`

The project is connected to `BABTICH/kaio-prism`, so a push to `main` deploys production.

## Assets

- `public/kaio-prism-hero.jpg` is the optimized hero background, derived from the generated source image.
- `public/Gemini_Generated_Image_81zn8j81zn8j81zn.jpeg` is the original hero artwork.
- `public/PRISM rag-logo.png` is the large wordmark used as a faint hero watermark.
- `src/assets/medosa-app.png` captured from <https://medosa.app>
- `src/assets/kaioken-app.png` captured from <https://kaioken.vercel.app/>

Both cards link to the live product. The Kaioken card also links to its source repository.
