const { app, BrowserWindow, ipcMain } = require('electron');
const { execFile, spawn } = require('node:child_process');
const { existsSync } = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { promisify } = require('node:util');

const root = path.join(__dirname, '..');
const page = path.join(__dirname, 'index.html');
const python = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
let window;
let active = false;
let status = '';

async function queryDevices(flag) {
  if (!existsSync(python)) throw new Error('Python setup is missing. Run uv sync --python 3.12 --extra recorder in the project folder.');
  const { stdout } = await promisify(execFile)(python, ['main.py', flag], { cwd: root, timeout: 5000 });
  return JSON.parse(stdout);
}

function sendStatus(message) {
  status = message;
  if (window && !window.isDestroyed()) window.webContents.send('recorder:status', { active, message });
}

function register(channel, handler) {
  ipcMain.handle(channel, (event, data) => {
    if (event.sender !== window?.webContents || event.senderFrame?.url !== pathToFileURL(page).href) {
      throw new Error('Unexpected window');
    }
    return handler(data);
  });
}

const listPorts = () => queryDevices('--list-ports-json');
register('recorder:ports', listPorts);
register('recorder:state', () => ({ active, message: status }));
register('recorder:launch', async ({ leader, follower, externalLeader, hikrobot }) => {
  if (active) throw new Error('Close the Recorder window before starting another session.');
  if (!follower || leader === follower) throw new Error('Choose a follower and a different port for the leader.');
  active = true;
  sendStatus('Checking USB ports…');
  try {
    const ports = new Set((await listPorts()).map(port => port.device));
    if (!ports.has(follower) || (leader && !ports.has(leader))) {
      throw new Error('A selected port is no longer connected. Refresh the port list.');
    }

    const args = ['main.py', '--record', '--follower', follower];
    if (hikrobot === true) args.push('--hikrobot');
    if (leader) args.push('--leader', leader);
    if (leader && externalLeader === true) args.push('--external-leader');
    const recorder = spawn(python, args, {
      cwd: root,
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let diagnostics = '';
    let spawnFailed = false;
    recorder.stdout.on('data', data => process.stdout.write(data));
    recorder.stderr.on('data', data => {
      process.stderr.write(data);
      diagnostics = (diagnostics + data).slice(-4000);
    });
    recorder.once('spawn', () => sendStatus('Recorder open. Use Swap roles in the recorder.'));
    recorder.once('error', error => {
      spawnFailed = true;
      active = false;
      sendStatus(`Recorder launch failed. ${error.message}`);
    });
    recorder.once('close', (code, signal) => {
      if (spawnFailed) return;
      active = false;
      if (code === 0) {
        sendStatus('Recorder closed.');
      } else {
        const detail = diagnostics.trim().split('\n').at(-1);
        sendStatus(`Recorder exited (${code ?? signal}). ${detail || 'Check the USB connection and try again.'}`);
      }
    });
  } catch (error) {
    active = false;
    sendStatus(error.message);
  }
});

function createWindow() {
  window = new BrowserWindow({
    title: 'JESTER Connections',
    width: 625,
    height: 370,
    minWidth: 470,
    minHeight: 330,
    backgroundColor: '#191919',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
    },
  });
  window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  window.webContents.on('will-navigate', event => event.preventDefault());
  window.on('close', event => {
    if (!active) return;
    event.preventDefault();
    sendStatus('Close the recorder first to finish saving.');
  });
  window.loadFile(page);
}

app.whenReady().then(createWindow);
app.on('window-all-closed', () => app.quit());
