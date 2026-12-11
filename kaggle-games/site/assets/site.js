const byId = (id) => document.getElementById(id);
const board = byId("board");
const scoreRegion = byId("scores");
const status = byId("status");
const errorMessage = byId("form-error");
const compareButton = byId("compare");
const copyButton = byId("copy");
const scoreFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 });
const inputFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 4 });

let catalog;
let sides;
let activeRequest;

function showError(message = "") {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function createField(name, fields) {
  const field = catalog.fields[name];
  const label = document.createElement("label");
  label.className = "field";
  const title = document.createElement("span");
  title.textContent = field.label;
  const input = document.createElement(field.options ? "select" : "input");
  if (field.options) {
    input.add(new Option("Пропустить", ""));
    for (const value of field.options) input.add(new Option(field.option_labels?.[value] ?? value, value));
  } else {
    input.type = "number";
    input.min = field.min;
    input.max = field.max;
    input.step = field.step;
    input.placeholder = "Пропустить";
  }
  fields.set(name, input);
  label.append(title, input);
  return label;
}

function createScenario(letter) {
  const card = byId("scenario-template").content.firstElementChild.cloneNode(true);
  card.classList.add(`scenario-${letter.toLowerCase()}`);
  card.querySelector(".tag").textContent = letter;
  card.querySelector("h3").textContent = `Сценарий ${letter}`;
  card.setAttribute("aria-label", `Сценарий ${letter}`);
  const preset = card.querySelector(".preset");
  preset.setAttribute("aria-label", `Демо-игра для сценария ${letter}`);
  preset.add(new Option("Свой вариант", ""));
  for (const demo of catalog.presets) preset.add(new Option(demo.name, demo.id));
  const title = card.querySelector(".scenario-name");
  title.placeholder = `Сценарий ${letter}`;
  title.setAttribute("aria-label", `Название сценария ${letter}`);
  const fields = new Map();
  card.querySelector(".core-fields").append(...catalog.core.map((name) => createField(name, fields)));
  card.querySelector(".detail-fields").append(...catalog.details.map((name) => createField(name, fields)));
  byId("scenario-grid").append(card);
  const side = { letter, preset, title, fields };
  preset.addEventListener("change", () => {
    const example = catalog.presets.find((demo) => demo.id === preset.value);
    if (example) {
      fillScenario(side, example);
      compare();
    }
  });
  for (const input of [title, ...fields.values()]) {
    input.addEventListener("input", () => {
      preset.value = "";
      markEdited();
    });
  }
  return side;
}

function fillScenario(side, draft) {
  side.title.value = draft.name;
  side.preset.value = draft.id ?? "";
  for (const [name, input] of side.fields) input.value = draft.values[name] ?? "";
}

function readScenario(side) {
  const values = {};
  for (const [name, input] of side.fields) {
    if (!input.validity.valid) {
      const details = input.closest("details");
      if (details) details.open = true;
      input.reportValidity();
      throw new Error(`Проверьте поле «${catalog.fields[name].label}» в сценарии ${side.letter}.`);
    }
    values[name] = input.value === "" ? null : catalog.fields[name].kind === "number" ? Number(input.value) : input.value;
  }
  return { name: side.title.value.trim() || `Сценарий ${side.letter}`, values };
}

function markEdited(message = "Параметры изменились. Сравните сценарии ещё раз.") {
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

function renderChanges(left, right) {
  const changed = Object.keys(catalog.fields).filter((name) => left.values[name] !== right.values[name]);
  const container = byId("change-list");
  byId("change-count").textContent = `(${changed.length})`;
  if (!changed.length) {
    const message = document.createElement("p");
    message.textContent = "Сценарии совпадают по всем характеристикам модели.";
    container.replaceChildren(message);
  } else {
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    for (const label of ["Параметр", "Сценарий A", "Сценарий B"]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      head.append(cell);
    }
    const body = table.createTBody();
    for (const name of changed) {
      const row = body.insertRow();
      for (const value of [catalog.fields[name].label, displayValue(name, left.values[name]), displayValue(name, right.values[name])]) {
        row.insertCell().textContent = value;
      }
    }
    container.replaceChildren(table);
  }
  byId("changes").hidden = false;
}

function renderScores(profiles, predictions) {
  const points = predictions.map(({ target }) => Math.round(target * 1000) / 10);
  const [a, b] = points;
  const leader = a === b ? null : a > b ? 0 : 1;
  for (const [index, letter] of ["a", "b"].entries()) {
    byId(`name-${letter}`).textContent = profiles[index].name;
    byId(`value-${letter}`).textContent = scoreFormat.format(points[index]);
    byId(`bar-${letter}`).style.width = `${points[index]}%`;
    byId(`score-${letter}`).classList.toggle("ahead", index === leader);
  }
  byId("leader").textContent = leader === null
    ? "Оценки равны при округлении"
    : `Выше оценка у сценария ${sides[leader].letter}`;
  byId("difference").textContent = `Разница в баллах · ${scoreFormat.format(Math.abs(a - b))}`;
  byId("verdict").hidden = false;
  status.textContent = "Оценка ансамбля v7";
  board.classList.remove("stale");
  renderChanges(...profiles);
}

async function compare() {
  activeRequest?.abort();
  const controller = new AbortController();
  activeRequest = controller;
  showError();
  try {
    const profiles = sides.map(readScenario);
    compareButton.disabled = true;
    scoreRegion.setAttribute("aria-busy", "true");
    status.textContent = "Считаем оценки…";
    const response = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ left: profiles[0].values, right: profiles[1].values }),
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
    if (!controller.signal.aborted) renderScores(profiles, predictions);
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
  compare();
});

copyButton.addEventListener("click", () => {
  try {
    const draft = readScenario(sides[0]);
    fillScenario(sides[1], { name: `${draft.name.slice(0, 68)} · вариант`, values: draft.values });
    markEdited("Сценарий A скопирован. Измените любой параметр B и нажмите «Сравнить сценарии».");
  } catch (error) {
    showError(error.message);
  }
});

async function start() {
  const response = await fetch("/form");
  if (!response.ok) throw new Error();
  catalog = await response.json();
  sides = [createScenario("A"), createScenario("B")];
  sides.forEach((side, index) => fillScenario(side, catalog.presets[index]));
  byId("scenario-grid").removeAttribute("aria-busy");
  copyButton.disabled = false;
  await compare();
}

start().catch(() => {
  status.textContent = "Форма не загрузилась";
  scoreRegion.setAttribute("aria-busy", "false");
  byId("scenario-grid").removeAttribute("aria-busy");
  showError("Обновите страницу для повторного подключения.");
});
