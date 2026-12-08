const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('connections', {
  listPorts: () => ipcRenderer.invoke('recorder:ports'),
  getState: () => ipcRenderer.invoke('recorder:state'),
  launch: settings => ipcRenderer.invoke('recorder:launch', settings),
  onState: callback => ipcRenderer.on('recorder:status', (_event, state) => callback(state)),
});
