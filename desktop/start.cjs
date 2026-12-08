const { spawnSync } = require('node:child_process');
const path = require('node:path');
const electron = require('electron');

// Some editor terminals set this for their Node helpers.
const env = { ...process.env };
delete env.ELECTRON_RUN_AS_NODE;
const result = spawnSync(electron, [path.join(__dirname, '..')], { env, stdio: 'inherit' });
if (result.error) console.error(result.error.message);
process.exitCode = result.status ?? 1;
