const byId = (id) => document.getElementById(id);
const board = byId("board");
const scoreRegion = byId("scores");
const status = byId("status");
const errorMessage = byId("form-error");
const compareButton = byId("compare");
const addGameButton = byId("add-game");
const scoreFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 });
const inputFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 4 });
const STORAGE_KEY = "sgtu-release-games";
const GAME_ACCENTS = ["#c6ec79", "#f1bf79", "#78dac1", "#f39281", "#e7d578", "#dfa3bd"];

let catalog;
let sides = [];
let activeRequest;
let savedGames = [];
let experimentControl;

function showError(message = "") {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function toggleCustomField({ input, customInput }) {
  if (!customInput) return;
  const enabled = input.value === "custom";
  customInput.hidden = !enabled;
  customInput.disabled = !enabled;
}

function createField(name, fields) {
  const field = catalog.fields[name];
  const label = document.createElement("label");
  label.className = "field";
  const title = document.createElement("span");
  title.textContent = field.label;
  const input = document.createElement(field.options ? "select" : "input");
  let customInput;
  if (field.options) {
    input.add(new Option("Пропустить", ""));
    for (const value of field.options) input.add(new Option(field.option_labels?.[value] ?? value, value));
    if (field.custom_max_length) {
      input.add(new Option("Свой движок", "custom"));
      customInput = document.createElement("input");
      customInput.type = "text";
      customInput.required = true;
      customInput.maxLength = field.custom_max_length;
      customInput.placeholder = "Название движка";
      customInput.setAttribute("aria-label", "Название своего движка");
    }
  } else {
    input.type = "number";
    input.min = field.min;
    input.max = field.max;
    input.step = field.step;
    input.placeholder = "Пропустить";
  }
  const control = { input, customInput };
  fields.set(name, control);
  label.append(title, input);
  if (!customInput) return label;

  const group = document.createElement("div");
  group.className = "custom-field";
  group.append(label, customInput);
  toggleCustomField(control);
  input.addEventListener("change", () => {
    toggleCustomField(control);
    if (!customInput.disabled) customInput.focus();
  });
  return group;
}

function renderGameOptions(side) {
  const selected = side.preset.value;
  side.preset.replaceChildren(new Option("Добавить новую игру", "new"));
  for (const [label, games] of [["Демо-игры", catalog.presets], ["Мои игры", savedGames]]) {
    if (!games.length) continue;
    const group = document.createElement("optgroup");
    group.label = label;
    group.append(...games.map((game) => new Option(game.name, game.id)));
    side.preset.append(group);
  }
  side.preset.value = [...side.preset.options].some((option) => option.value === selected) ? selected : "new";
}

function restoreGames() {
  try {
    const games = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(games) ? games.filter((game) =>
      typeof game?.id === "string" && game.id.startsWith("own-") &&
      typeof game.name === "string" && game.values && typeof game.values === "object"
    ) : [];
  } catch {
    return [];
  }
}

function gameMessage(side, message = "") {
  side.message.textContent = message;
  side.message.hidden = !message;
}

function saveGame(side) {
  showError();
  try {
    if (!side.title.value.trim()) {
      side.title.focus();
      throw new Error(`Укажите название игры ${side.number}.`);
    }
    const draft = readScenario(side);
    if (!Object.values(draft.values).some((value) => value !== null)) {
      throw new Error(`Заполните хотя бы один параметр игры ${side.number}.`);
    }
    const ownedId = savedGames.find((game) => game.id === side.loadedId)?.id;
    const id = ownedId ?? `own-${globalThis.crypto?.randomUUID?.() ?? Date.now()}`;
    const game = { id, ...draft };
    const updated = ownedId ? savedGames.map((item) => item.id === id ? game : item) : [...savedGames, game];
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    savedGames = updated;
    sides.forEach(renderGameOptions);
    fillScenario(side, game);
    gameMessage(side, `«${game.name}» сохранена в этом браузере.`);
  } catch (error) {
    showError(error instanceof DOMException ? "Браузер не смог сохранить игру." : error.message);
  }
}

function deleteGame(side) {
  const game = savedGames.find(({ id }) => id === side.loadedId);
  if (!game || !window.confirm(`Удалить «${game.name}» из списка «Мои игры»?`)) return;

  const remaining = savedGames.filter(({ id }) => id !== game.id);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(remaining));
  } catch {
    showError("Браузер не смог удалить игру.");
    return;
  }
  savedGames = remaining;
  for (const item of sides) {
    if (item.loadedId === game.id) {
      item.loadedId = null;
      item.deleteGameButton.hidden = true;
      gameMessage(item, "Игра удалена из списка. Параметры остались в форме.");
    }
    renderGameOptions(item);
  }
  showError();
  side.preset.focus();
}

function createScenario() {
  const card = byId("scenario-template").content.firstElementChild.cloneNode(true);
  const preset = card.querySelector(".preset");
  const title = card.querySelector(".scenario-name");
  const remove = card.querySelector(".remove-game");
  const deleteGameButton = card.querySelector(".delete-game");
  const fields = new Map();
  card.querySelector(".core-fields").append(...catalog.core.map((name) => createField(name, fields)));
  card.querySelector(".detail-fields").append(...catalog.details.map((name) => createField(name, fields)));
  byId("scenario-grid").append(card);
  const used = new Set(sides.map((side) => side.colorIndex));
  let colorIndex = 0;
  while (used.has(colorIndex)) colorIndex += 1;
  const accent = GAME_ACCENTS[colorIndex] ?? `hsl(${(colorIndex * 137.508) % 360} 65% 72%)`;
  card.style.setProperty("--side", accent);
  const side = { card, remove, deleteGameButton, preset, title, fields, colorIndex, accent, message: card.querySelector(".game-message"), loadedId: null };
  renderGameOptions(side);
  preset.addEventListener("change", () => {
    if (preset.value === "new") {
      fillScenario(side, { name: "", values: {} });
      markEdited(`Заполните параметры игры ${side.number}.`);
      title.focus();
      return;
    }
    const example = [...catalog.presets, ...savedGames].find((game) => game.id === preset.value);
    if (example) {
      fillScenario(side, example);
      compare();
    }
  });
  card.addEventListener("input", (event) => {
    if (event.target === preset) return;
    gameMessage(side);
    markEdited();
  });
  remove.addEventListener("click", () => {
    if (sides.length <= 2) return;
    sides = sides.filter((item) => item !== side);
    card.remove();
    updateScenarios();
    markEdited("Игра убрана из сравнения. Обновите оценки.");
    resetScores();
    addGameButton.focus();
  });
  card.querySelector(".save-game").addEventListener("click", () => saveGame(side));
  deleteGameButton.addEventListener("click", () => deleteGame(side));
  return side;
}

function updateScenarios() {
  sides.forEach((side, index) => {
    side.number = index + 1;
    const label = `Игра ${side.number}`;
    side.card.querySelector("h3").textContent = label;
    side.card.setAttribute("aria-label", label);
    side.preset.setAttribute("aria-label", `Выбор игры ${side.number}`);
    side.title.placeholder = label;
    side.title.setAttribute("aria-label", `Название игры ${side.number}`);
    side.remove.hidden = sides.length <= 2;
    side.remove.setAttribute("aria-label", `Убрать игру ${side.number} из сравнения`);
  });
}

function setField(name, control, value = "") {
  const { input, customInput } = control;
  if (customInput) {
    const isCustom = value !== "" && !catalog.fields[name].options.includes(value);
    input.value = isCustom ? "custom" : value;
    customInput.value = isCustom ? value : "";
    toggleCustomField(control);
  } else {
    input.value = value;
  }
}

function readField(name, control, context = "") {
  const input = control.customInput && control.input.value === "custom" ? control.customInput : control.input;
  if (!input.validity.valid || (input.required && !input.value.trim())) {
    const details = input.closest("details");
    if (details) details.open = true;
    input.reportValidity();
    throw new Error(`Проверьте поле «${catalog.fields[name].label}»${context}.`);
  }
  const value = input.value.trim();
  return value === "" ? null : catalog.fields[name].kind === "number" ? Number(value) : value;
}

function fillScenario(side, draft) {
  side.loadedId = draft.id ?? null;
  side.title.value = draft.name;
  side.preset.value = draft.id ?? "new";
  side.deleteGameButton.hidden = !savedGames.some(({ id }) => id === side.loadedId);
  for (const [name, control] of side.fields) setField(name, control, draft.values[name] ?? "");
  gameMessage(side);
}

function readScenario(side) {
  const values = {};
  for (const [name, control] of side.fields) values[name] = readField(name, control, ` для игры ${side.number}`);
  return { name: side.title.value.trim() || `Игра ${side.number}`, values };
}

function markEdited(message = "Параметры изменились. Сравните игры ещё раз.") {
  activeRequest?.abort();
  compareButton.disabled = false;
  scoreRegion.setAttribute("aria-busy", "false");
  status.textContent = message;
  board.classList.add("stale");
  byId("changes").hidden = true;
  showError();
}

function displayValue(name, value) {
  if (value === null) return "Пропущено";
  return catalog.fields[name].option_labels?.[value] ?? (typeof value === "number" ? inputFormat.format(value) : value);
}

function renderChanges(profiles) {
  const changed = Object.keys(catalog.fields).filter((name) =>
    profiles.some(({ values }) => values[name] !== profiles[0].values[name])
  );
  const container = byId("change-list");
  byId("change-count").textContent = `(${changed.length})`;
  if (!changed.length) {
    const message = document.createElement("p");
    message.textContent = "Игры совпадают по всем характеристикам модели.";
    container.replaceChildren(message);
  } else {
    const table = document.createElement("table");
    if (profiles.length > 2) table.style.minWidth = `${18 + profiles.length * 9}rem`;
    const head = table.createTHead().insertRow();
    for (const label of ["Параметр", ...profiles.map(({ name }) => name)]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      head.append(cell);
    }
    const body = table.createTBody();
    for (const name of changed) {
      const row = body.insertRow();
      for (const value of [catalog.fields[name].label, ...profiles.map(({ values }) => displayValue(name, values[name]))]) {
        row.insertCell().textContent = value;
      }
    }
    container.replaceChildren(table);
  }
  byId("changes").hidden = false;
}

function renderScoreCards(profiles, points = []) {
  const highest = Math.max(...points);
  const hasLeader = highest > Math.min(...points);
  scoreRegion.replaceChildren(...profiles.map(({ name }, index) => {
    const card = byId("score-template").content.firstElementChild.cloneNode(true);
    card.style.setProperty("--side", sides[index].accent);
    card.querySelector("h3").textContent = name;
    if (points.length) {
      card.querySelector("strong").textContent = scoreFormat.format(points[index]);
      card.querySelector(".score-track span").style.width = `${points[index]}%`;
      const leading = hasLeader && points[index] === highest;
      card.classList.toggle("ahead", leading);
      card.querySelector(".leader-badge").hidden = !leading;
    }
    return card;
  }));
}

function resetScores() {
  byId("verdict").hidden = true;
  renderScoreCards(sides.map((side) => ({ name: side.title.value.trim() || `Игра ${side.number}` })));
}

function renderScores(profiles, predictions) {
  const points = predictions.map(({ target }) => Math.round(target * 1000) / 10);
  const highest = Math.max(...points);
  const spread = highest - Math.min(...points);
  const leaders = profiles.filter((_, index) => points[index] === highest);
  renderScoreCards(profiles, points);
  byId("leader").textContent = spread === 0
    ? "Оценки равны при округлении"
    : leaders.length === 1
      ? `Выше оценка у игры «${leaders[0].name}»`
      : `Выше оценка у игр ${leaders.map(({ name }) => `«${name}»`).join(", ")}`;
  byId("difference").textContent = `Разница в баллах · ${scoreFormat.format(spread)}`;
  byId("verdict").hidden = false;
  status.textContent = `Модель: ${catalog.model}`;
  board.classList.remove("stale");
  renderChanges(profiles);
}

async function compare(showResult = false) {
  activeRequest?.abort();
  const controller = new AbortController();
  activeRequest = controller;
  showError();
  try {
    const profiles = sides.map(readScenario);
    compareButton.disabled = true;
    scoreRegion.setAttribute("aria-busy", "true");
    status.textContent = "Считаем оценки…";
    const response = await fetch("/compare-many", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profiles: profiles.map(({ values }) => values) }),
      signal: controller.signal,
    });
    if (!response.ok) {
      if (response.status === 422) {
        const { detail } = await response.json();
        if (Array.isArray(detail) && detail.every((item) => typeof item === "string")) throw new Error(detail.join(" "));
      }
      throw new Error("Сервис временно недоступен. Попробуйте ещё раз.");
    }
    const predictions = await response.json();
    if (!controller.signal.aborted) {
      renderScores(profiles, predictions);
      if (showResult) board.focus();
    }
  } catch (error) {
    if (error.name !== "AbortError") {
      status.textContent = "Оценка не обновилась";
      showError(error.message);
    }
  } finally {
    if (activeRequest === controller) {
      compareButton.disabled = false;
      scoreRegion.setAttribute("aria-busy", "false");
    }
  }
}

byId("release-form").addEventListener("submit", (event) => {
  event.preventDefault();
  compare(true);
});

addGameButton.addEventListener("click", () => {
  const side = createScenario();
  sides.push(side);
  updateScenarios();
  markEdited(`Выберите игру ${side.number} и обновите оценки.`);
  resetScores();
  side.preset.focus();
});

function renderExperimentField() {
  const name = byId("experiment-field").value;
  const fields = new Map();
  const element = createField(name, fields);
  experimentControl = fields.get(name);
  const control = sides[0].fields.get(name);
  const input = control.customInput && control.input.value === "custom" ? control.customInput : control.input;
  const value = input.value;
  setField(name, experimentControl, catalog.fields[name].kind === "number" && value !== "" ? Number(value) : value);
  element.querySelector("label span")?.replaceChildren("Новое значение");
  byId("experiment-value").replaceChildren(element);
  byId("experiment-error").hidden = true;
}

byId("experiment-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const errorMessage = byId("experiment-error");
  errorMessage.hidden = true;
  try {
    const key = byId("experiment-field").value;
    const draft = readScenario(sides[0]);
    const value = readField(key, experimentControl);
    if (draft.values[key] === value) throw new Error("Укажите значение, которое отличается от первой игры.");
    const values = { ...draft.values, [key]: value };
    if (Object.values(values).every((item) => item === null)) throw new Error("Заполните хотя бы один параметр.");
    const side = createScenario();
    sides.push(side);
    updateScenarios();
    fillScenario(side, { name: `${draft.name.slice(0, 68)} · вариант`, values });
    resetScores();
    compare(true);
  } catch (error) {
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  }
});

async function start() {
  const response = await fetch("/form");
  if (!response.ok) throw new Error();
  catalog = await response.json();
  savedGames = restoreGames();
  sides.push(createScenario());
  sides.push(createScenario());
  updateScenarios();
  sides.forEach((side, index) => fillScenario(side, catalog.presets[index]));
  byId("scenario-grid").removeAttribute("aria-busy");
  addGameButton.disabled = false;
  const experiment = byId("experiment");
  const parameter = byId("experiment-field");
  parameter.append(...Object.entries(catalog.fields).map(([name, field]) => new Option(field.label, name)));
  parameter.value = catalog.core[1];
  renderExperimentField();
  parameter.addEventListener("change", renderExperimentField);
  experiment.addEventListener("toggle", () => { if (experiment.open) renderExperimentField(); });
  experiment.hidden = false;
  resetScores();
  await compare();
}

start().catch(() => {
  status.textContent = "Форма не загрузилась";
  scoreRegion.setAttribute("aria-busy", "false");
  byId("scenario-grid").removeAttribute("aria-busy");
  showError("Обновите страницу для повторного подключения.");
});
