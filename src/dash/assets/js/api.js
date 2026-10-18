// Router API calls. Callers catch failures and keep the last good state.
const getJson = async (url) => (await fetch(url)).json();

export const getStatus = () => getJson('/router');
export const getLive = () => getJson('/status');
export const getModels = () => getJson('/router/models');
export const getGpu = () => getJson('/router/gpu');
export const getHistory = (params) => getJson(`/router/history?${params}`);

// POST: they change what runs, and a GET is what a page elsewhere can send with an <img> (P2.8-3)
export const routerCommand = (action) => fetch(`/router/${action}`, { method: 'POST' });
export const clearHistory = () => fetch('/router/reset_history', { method: 'POST' });

export const modelAction = (action, model) => fetch(`/models/${action}`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ model }),
});
