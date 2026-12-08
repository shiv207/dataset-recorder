const field = id => document.getElementById(id);
const form = field('settings');
const leader = field('leader');
const follower = field('follower');
const external = field('external');
const hikrobot = field('hikrobot');
const refresh = field('refresh');
const swap = field('swap');
const launch = field('launch');
const status = field('status');
let active = false;
let scanning = false;
let ports = [];
let message = '';

const preferences = JSON.parse(localStorage.getItem('connections') || '{}');
external.checked = preferences.externalLeader === true;
hikrobot.checked = preferences.hikrobot !== false;

function update() {
  const samePort = leader.value && leader.value === follower.value;
  const locked = active || scanning;
  refresh.disabled = locked;
  follower.disabled = locked || ports.length === 0;
  leader.disabled = follower.disabled;
  swap.disabled = locked || !leader.value || !follower.value || samePort;
  external.disabled = locked || !leader.value;
  hikrobot.disabled = locked;
  launch.disabled = locked || !follower.value || samePort;
  status.textContent = samePort ? 'Choose different ports for the leader and follower.' : message;
  field('home-note').hidden = locked || !leader.value || !follower.value || samePort || external.checked;
}

function saveSelection() {
  localStorage.setItem('connections', JSON.stringify({
    leader: leader.value,
    follower: follower.value,
    externalLeader: external.checked,
    hikrobot: hikrobot.checked,
  }));
}

function populate(select, placeholder, selected) {
  select.replaceChildren(new Option(placeholder, ''));
  for (const port of ports) {
    const option = new Option(port.device, port.device);
    option.title = port.description;
    select.add(option);
  }
  select.value = ports.some(port => port.device === selected) ? selected : '';
}

async function scan(saved = { leader: leader.value, follower: follower.value }) {
  scanning = true;
  message = 'Checking devices…';
  update();
  try {
    ports = await window.connections.listPorts();
    populate(leader, 'None (one Dobot)', saved.leader);
    populate(follower, 'Select a USB port', saved.follower || (ports.length === 1 ? ports[0].device : ''));
    message = ports.length ? `${ports.length} USB ${ports.length === 1 ? 'port' : 'ports'} found.`
      : 'No USB ports. Connect the Dobot and refresh.';
  } catch (error) {
    ports = [];
    populate(leader, 'None (one Dobot)');
    populate(follower, 'Select a USB port');
    message = error.message;
  } finally {
    scanning = false;
    update();
  }
}

window.connections.onState(state => {
  active = state.active;
  message = state.message;
  update();
});
refresh.addEventListener('click', () => scan());
form.addEventListener('input', () => {
  saveSelection();
  update();
});
swap.addEventListener('click', () => {
  [leader.value, follower.value] = [follower.value, leader.value];
  saveSelection();
  update();
});
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (launch.disabled) return;
  active = true;
  update();
  try {
    await window.connections.launch({
      leader: leader.value,
      follower: follower.value,
      externalLeader: external.checked,
      hikrobot: hikrobot.checked,
    });
  } catch (error) {
    active = false;
    message = error.message;
    update();
  }
});

window.connections.getState().then(state => {
  if (state.active) {
    active = true;
    message = state.message;
    update();
  } else {
    scan(preferences);
  }
});
