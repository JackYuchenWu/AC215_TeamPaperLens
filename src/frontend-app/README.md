# frontend-app

React and TypeScript web app, served by nginx in production.

```sh
npm install
npm run dev              # http://localhost:5173, API proxied to http://localhost:8000
VITE_MOCK=1 npm run dev  # without a backend
npm test
```
