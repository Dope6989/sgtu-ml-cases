const byId = (id) => document.getElementById(id);
const profileForm = byId("profile-form");
const compareForm = byId("comparison-form");
const assessButton = byId("assess");
const resetButton = byId("reset-profile");
const compareButton = byId("compare");
const leftSelect = byId("left-profile");
const rightSelect = byId("right-profile");
const compareResult = byId("comparison-result");
const profileError = byId("profile-error");
const compareError = byId("comparison-error");
const inputs = new Map();
const profileButtons = new Map();
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });
const points = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 });

let formData;
let currentPreset;
let changed = false;
let assessmentRequest;
let comparisonRequest;

function showError(element, message = "") {
  element.textContent = message;
  element.hidden = message === "";
}

function renderField(key) {
  const field = formData.fields[key];
  const wrapper = document.createElement("div");
  wrapper.className = "field";
  const label = document.createElement("label");
  label.htmlFor = `field-${key}`;
  label.textContent = field.label;
  const input = document.createElement(field.options ? "select" : "input");
  input.id = label.htmlFor;
  input.name = key;
  input.title = field.description;
  wrapper.append(label, input);
  if (field.options) {
    input.add(new Option("Пропустить", ""));
    for (const option of field.options) input.add(new Option(option.label, option.value));
  } else {
    input.type = "number";
    input.step = "any";
    input.min = field.min;
    input.max = field.max;
    const hint = document.createElement("small");
    hint.id = `${input.id}-scale`;
    hint.textContent = `${field.min}–${field.max}${field.unit ? ` ${field.unit}` : ""}`;
    input.setAttribute("aria-describedby", hint.id);
    wrapper.append(hint);
  }
  inputs.set(key, input);
  return wrapper;
}

function renderProfiles() {
  const container = byId("presets");
  for (const profile of formData.presets) {
    const button = document.createElement("button");
    button.className = "preset";
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    const name = document.createElement("strong");
    name.textContent = profile.name;
    const summary = document.createElement("span");
    summary.textContent = profile.summary;
    button.append(name, summary);
    button.addEventListener("click", () => selectProfile(profile));
    profileButtons.set(profile.id, button);
    container.append(button);
  }
  container.removeAttribute("aria-busy");
}

function renderFields() {
  byId("quick-fields").append(...formData.quick_fields.map(renderField));
  for (const category of formData.groups) {
    const details = document.createElement("details");
    details.className = "field-group";
    const title = document.createElement("summary");
    title.textContent = category.title;
    const grid = document.createElement("div");
    grid.className = "field-grid";
    for (const key of category.fields) {
      if (!inputs.has(key)) grid.append(renderField(key));
    }
    details.append(title, grid);
    byId("profile-groups").append(details);
  }
}

function clearComparison() {
  comparisonRequest?.abort();
  compareResult.replaceChildren();
  showError(compareError);
  compareButton.disabled = false;
}

function selectProfile(profile) {
  const previous = currentPreset;
  currentPreset = profile;
  changed = false;
  const alternative = previous ?? formData.presets.find((candidate) => candidate.id !== profile.id);
  if (alternative.id !== profile.id) {
    if (leftSelect.value === "current" && rightSelect.value === profile.id) rightSelect.value = alternative.id;
    if (rightSelect.value === "current" && leftSelect.value === profile.id) leftSelect.value = alternative.id;
  }
  for (const [id, button] of profileButtons) button.setAttribute("aria-pressed", id === profile.id);
  for (const [key, input] of inputs) input.value = profile.values[key] ?? "";
  resetButton.disabled = true;
  clearComparison();
  return assess();
}

function profileName() {
  return changed ? `${currentPreset.name} · с правками` : currentPreset.name;
}

function readProfile() {
  const values = {};
  for (const [key, input] of inputs) {
    if (!input.validity.valid) {
      for (let section = input.closest("details"); section; section = section.parentElement.closest("details")) {
        section.open = true;
      }
      input.reportValidity();
      throw new Error("Проверьте выделенное поле.");
    }
    values[key] = input.value === "" ? null : Number(input.value);
  }
  return values;
}

async function post(path, data, signal) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
    signal,
  });
  if (response.ok) return response.json();
  if (response.status === 422) {
    const { detail } = await response.json();
    if (Array.isArray(detail) && detail.every((message) => typeof message === "string")) {
      throw new Error(detail.join(" "));
    }
  }
  throw new Error("Сервис временно недоступен. Попробуйте ещё раз.");
}

function renderAssessment(result, name) {
  const high = result.job_at_risk === 1;
  const gauge = byId("gauge");
  gauge.style.setProperty("--score", `${result.probability * 100}%`);
  gauge.setAttribute("aria-valuenow", (result.probability * 100).toFixed(1));
  byId("result-score").textContent = percent.format(result.probability);
  byId("result-profile").textContent = name;
  const badge = byId("result-class");
  badge.textContent = `Класс ${result.job_at_risk}`;
  badge.hidden = false;
  byId("result-heading").textContent = high ? "Высокий потенциал ускорения" : "Ограниченный потенциал ускорения";
  byId("result-description").textContent = high
    ? "По оценке модели, ИИ может существенно ускорить выполнение как минимум половины рабочих задач с учётом их весов."
    : "По оценке модели, существенное ускорение возможно для меньшей части рабочих задач с учётом их весов.";
  byId("result-threshold").textContent = `Порог класса 1 · ${percent.format(result.threshold)}`;
  byId("training-summary").textContent = high
    ? "Для этого профиля можно начать с добровольного пилота на одной типовой задаче."
    : "Для этого профиля начните с отдельной вспомогательной задачи, которую команда сама выберет для пробы.";
  byId("training-practice").textContent = high
    ? "Выберите повторяющуюся задачу, попробуйте выполнить её с ИИ и сравните время и качество результата."
    : "Проведите короткое занятие на вспомогательной задаче, например на подготовке чек-листа или инструкции.";
  byId("training-mentor").textContent = "Договоритесь с наставником, который поможет выбрать инструмент и проверить первые результаты.";
  byId("training-time").textContent = "Выделите рабочее время на обучение и обсудите с командой, какой смежный навык стоит развить.";
}

async function assess() {
  showError(profileError);
  assessmentRequest?.abort();
  const controller = new AbortController();
  assessmentRequest = controller;
  try {
    const values = readProfile();
    const name = profileName();
    assessButton.disabled = true;
    byId("result-profile").textContent = "Получаем прогноз…";
    const result = await post("/predict", values, controller.signal);
    renderAssessment(result, name);
    if (!compareResult.childElementCount) await runComparison();
  } catch (error) {
    if (error.name !== "AbortError") {
      byId("result-profile").textContent = "Оценка не обновилась";
      showError(profileError, error.message);
    }
  } finally {
    if (assessmentRequest === controller) assessButton.disabled = false;
  }
}

function comparisonProfile(id) {
  if (id === "current") return { name: profileName(), values: readProfile() };
  return formData.presets.find((profile) => profile.id === id);
}

function comparisonEntry(profile, result) {
  const entry = document.createElement("div");
  entry.className = "comparison-entry";
  const caption = document.createElement("div");
  caption.className = "comparison-caption";
  const name = document.createElement("span");
  name.textContent = profile.name;
  const value = document.createElement("small");
  value.textContent = `${percent.format(result.probability)} · Класс ${result.job_at_risk}`;
  caption.append(name, value);
  const bar = document.createElement("div");
  bar.className = "bar";
  bar.setAttribute("aria-hidden", "true");
  const fill = document.createElement("span");
  fill.style.width = `${result.probability * 100}%`;
  bar.append(fill);
  entry.append(caption, bar);
  return entry;
}

async function runComparison() {
  showError(compareError);
  comparisonRequest?.abort();
  const controller = new AbortController();
  comparisonRequest = controller;
  try {
    const left = comparisonProfile(leftSelect.value);
    const right = comparisonProfile(rightSelect.value);
    compareButton.disabled = true;
    const [first, second] = await post("/compare", { left: left.values, right: right.values }, controller.signal);
    const delta = document.createElement("p");
    delta.className = "comparison-delta";
    delta.textContent = `Разница оценок класса 1 · ${points.format(Math.abs(first.probability - second.probability) * 100)} п. п.`;
    compareResult.replaceChildren(comparisonEntry(left, first), comparisonEntry(right, second), delta);
  } catch (error) {
    if (error.name !== "AbortError") showError(compareError, error.message);
  } finally {
    if (comparisonRequest === controller) compareButton.disabled = false;
  }
}

async function start() {
  const response = await fetch("/form");
  if (!response.ok) throw new Error();
  formData = await response.json();
  renderProfiles();
  renderFields();
  for (const select of [leftSelect, rightSelect]) {
    select.add(new Option("Текущий профиль", "current"));
    for (const profile of formData.presets) select.add(new Option(profile.name, profile.id));
    select.disabled = false;
    select.addEventListener("change", clearComparison);
  }
  rightSelect.value = formData.presets[1].id;
  await selectProfile(formData.presets[0]);
}

profileForm.addEventListener("input", () => {
  assessmentRequest?.abort();
  changed = true;
  assessButton.disabled = false;
  resetButton.disabled = false;
  byId("result-profile").textContent = "Профиль изменён · пересчитайте оценку";
  if ([leftSelect.value, rightSelect.value].includes("current")) clearComparison();
  showError(profileError);
});

profileForm.addEventListener("submit", (event) => { event.preventDefault(); assess(); });
compareForm.addEventListener("submit", (event) => { event.preventDefault(); runComparison(); });
resetButton.addEventListener("click", () => selectProfile(currentPreset));

document.querySelectorAll("nav a").forEach((link) => {
  link.addEventListener("click", () => {
    document.querySelector("nav [aria-current]")?.removeAttribute("aria-current");
    link.setAttribute("aria-current", "location");
  });
});

start().catch(() => {
  byId("result-profile").textContent = "Модель недоступна";
  byId("result-heading").textContent = "Форма не загрузилась";
  showError(profileError, "Обновите страницу для повторного подключения.");
});
