const byId = (id) => document.getElementById(id);
const profileForm = byId("profile-form");
const compareForm = byId("comparison-form");
const assessButton = byId("assess");
const resetButton = byId("reset-profile");
const compareButton = byId("compare");
const addComparisonButton = byId("add-comparison-profile");
const comparisonProfiles = byId("comparison-profiles");
const comparisonSelects = () => [...compareForm.querySelectorAll("select")];
const compareResult = byId("comparison-result");
const profileError = byId("profile-error");
const compareError = byId("comparison-error");
const profileMessage = byId("profile-message");
const profileNameInput = byId("profile-name");
const profileSearch = byId("profile-search");
const newProfileButton = byId("new-profile");
const saveProfileButton = byId("save-profile");
const deleteProfileButton = byId("delete-profile");
const inputs = new Map();
const profileButtons = new Map();
const STORAGE_KEY = "sgtu-ai-occupation-profiles";
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });

let formData;
let currentPreset;
let savedProfiles = [];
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
  profileButtons.clear();
  for (const [containerId, profiles] of [["presets", formData.presets], ["saved-profiles", savedProfiles]]) {
    const buttons = profiles.map((profile) => {
      const button = document.createElement("button");
      button.className = "preset";
      button.type = "button";
      button.setAttribute("aria-pressed", String(profile.id === currentPreset?.id));
      const name = document.createElement("strong");
      name.textContent = profile.name;
      button.append(name);
      if (profile.summary) {
        const summary = document.createElement("span");
        summary.textContent = profile.summary;
        button.append(summary);
      }
      button.addEventListener("click", () => selectProfile(profile));
      profileButtons.set(profile.id, button);
      return button;
    });
    byId(containerId).replaceChildren(...buttons);
  }
  byId("empty-profiles").hidden = savedProfiles.length > 0;
  byId("profile-list").removeAttribute("aria-busy");
  filterProfiles();
}

function filterProfiles() {
  const normalize = (value) => value.toLocaleLowerCase("ru-RU").replaceAll("ё", "е");
  const words = normalize(profileSearch.value).trim().split(/\s+/).filter(Boolean);
  let matches = 0;
  for (const profile of [...formData.presets, ...savedProfiles]) {
    const text = normalize(`${profile.name} ${profile.summary ?? ""}`);
    const visible = words.every((word) => text.includes(word));
    profileButtons.get(profile.id).hidden = !visible;
    matches += Number(visible);
  }
  byId("search-empty").hidden = matches > 0;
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
  currentPreset = profile;
  changed = false;
  for (const [id, button] of profileButtons) button.setAttribute("aria-pressed", id === profile.id);
  for (const [key, input] of inputs) input.value = profile.values[key] ?? "";
  const custom = Boolean(profile.custom);
  byId("custom-profile").hidden = !custom;
  saveProfileButton.hidden = !custom;
  deleteProfileButton.hidden = !custom || !profile.id;
  saveProfileButton.textContent = profile.id ? "Сохранить изменения" : "Сохранить новый профиль";
  profileNameInput.value = custom ? profile.name : "";
  byId("profile-intro").textContent = profile.id
    ? "Уточните характеристики работы и запустите оценку."
    : "Назовите профиль и заполните известные характеристики. Пустые поля можно оставить.";
  resetButton.disabled = true;
  clearComparison();
  showError(profileMessage);
  if (profile.id) return assess();

  assessmentRequest?.abort();
  showError(profileError);
  assessButton.disabled = false;
  byId("result-profile").textContent = "Свой профиль";
  byId("result-heading").textContent = "Оцените свой профиль";
  byId("result-description").textContent = "Заполните хотя бы одну характеристику и нажмите «Оценить профиль».";
  byId("result-score").textContent = "—";
  byId("result-classification").hidden = true;
  const gauge = byId("gauge");
  gauge.style.setProperty("--score", "0%");
  gauge.style.removeProperty("--fill");
  gauge.removeAttribute("aria-valuenow");
  byId("training-practice").textContent = "На занятии сотрудник выполняет знакомую задачу с ИИ и проверяет результат по чек-листу: точность, полнота и соответствие рабочим требованиям.";
  profileNameInput.focus();
}

function profileName() {
  if (currentPreset.custom) return profileNameInput.value.trim() || "Свой профиль";
  return changed ? `${currentPreset.name} · с правками` : currentPreset.name;
}

function restoreProfiles() {
  try {
    const profiles = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]");
    return Array.isArray(profiles) ? profiles.filter((profile) =>
      typeof profile?.id === "string" && profile.id.startsWith("own-") &&
      typeof profile.name === "string" && profile.values && typeof profile.values === "object"
    ).map((profile) => ({ ...profile, custom: true })) : [];
  } catch {
    return [];
  }
}

function fillComparisonOptions(select) {
  const previous = select.value;
  select.replaceChildren(...[...formData.presets, ...savedProfiles].map(
    (profile) => new Option(profile.name, profile.id)
  ));
  if ([...select.options].some((option) => option.value === previous)) select.value = previous;
  select.disabled = false;
}

function refreshComparisonOptions() {
  const selects = comparisonSelects();
  const previous = selects.map((select) => select.value);
  const available = new Set([...formData.presets, ...savedProfiles].map((profile) => profile.id));
  const used = new Set(previous.filter((id) => available.has(id)));
  selects.forEach((select, index) => {
    fillComparisonOptions(select);
    if (!previous[index] || available.has(previous[index])) return;
    const replacement = [...select.options].find((option) => !used.has(option.value));
    if (replacement) select.value = replacement.value;
    used.add(select.value);
  });
}

function updateComparisonRows() {
  const rows = [...comparisonProfiles.children];
  rows.forEach((row, index) => {
    const number = index + 1;
    row.querySelector("label span").textContent = `Профиль ${number}`;
    const remove = row.querySelector("button");
    remove.hidden = rows.length <= 2;
    remove.setAttribute("aria-label", `Убрать профиль ${number} из сравнения`);
  });
}

function addComparisonProfile() {
  const used = new Set(comparisonSelects().map((select) => select.value));
  const row = document.createElement("div");
  row.className = "comparison-row";
  const label = document.createElement("label");
  const caption = document.createElement("span");
  const select = document.createElement("select");
  select.required = true;
  fillComparisonOptions(select);
  const next = [...select.options].find((option) => !used.has(option.value));
  if (next) select.value = next.value;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "button reset";
  remove.textContent = "Убрать";
  remove.addEventListener("click", () => {
    if (comparisonProfiles.children.length <= 2) return;
    row.remove();
    updateComparisonRows();
    clearComparison();
    addComparisonButton.focus();
  });
  label.append(caption, select);
  row.append(label, remove);
  comparisonProfiles.append(row);
  updateComparisonRows();
  return select;
}

async function saveProfile() {
  try {
    const name = profileNameInput.value.trim();
    if (!name) {
      profileNameInput.focus();
      throw new Error("Укажите название профиля.");
    }
    const values = readProfile();
    if (!Object.values(values).some((value) => value !== null)) throw new Error("Заполните хотя бы одну характеристику.");
    const id = currentPreset.id ?? `own-${globalThis.crypto?.randomUUID?.() ?? Date.now()}`;
    const profile = { id, name, values, custom: true };
    const updated = currentPreset.id
      ? savedProfiles.map((item) => item.id === id ? profile : item)
      : [...savedProfiles, profile];
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    savedProfiles = updated;
    refreshComparisonOptions();
    renderProfiles();
    const assessment = selectProfile(profile);
    showError(profileMessage, `«${name}» сохранён в этом браузере.`);
    await assessment;
  } catch (error) {
    showError(profileError, error instanceof DOMException ? "Браузер не смог сохранить профиль." : error.message);
  }
}

function deleteProfile() {
  const profile = currentPreset;
  if (!profile.custom || !profile.id) return;
  if (!window.confirm(`Удалить профиль «${profile.name}» из этого браузера?`)) return;

  const remaining = savedProfiles.filter((item) => item.id !== profile.id);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(remaining));
  } catch {
    showError(profileError, "Браузер не смог удалить профиль.");
    return;
  }

  savedProfiles = remaining;
  refreshComparisonOptions();
  clearComparison();
  renderProfiles();
  selectProfile(formData.presets[0]);
  showError(profileMessage, `Профиль «${profile.name}» удалён.`);
  profileButtons.get(formData.presets[0].id)?.focus();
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
  const hue = 195 * (1 - result.probability);
  gauge.style.setProperty("--fill", `hsl(${hue} 85% 65%)`);
  gauge.setAttribute("aria-valuenow", (result.probability * 100).toFixed(1));
  byId("result-score").textContent = percent.format(result.probability);
  byId("result-profile").textContent = name;
  const badge = byId("result-class");
  badge.textContent = result.job_at_risk;
  byId("class-meaning").textContent = high
    ? "ИИ может ускорить ≥ 50% задач"
    : "ИИ может ускорить < 50% задач";
  byId("result-classification").hidden = false;
  byId("result-heading").textContent = high ? "ИИ может помочь как минимум с половиной задач" : "ИИ может помочь с частью задач";
  byId("result-description").textContent = high
    ? "По оценке модели, ИИ может существенно ускорить выполнение как минимум половины рабочих задач с учётом их весов."
    : "По оценке модели, существенное ускорение возможно для меньшей части рабочих задач с учётом их весов.";
  byId("training-practice").textContent = high
    ? "Возьмите повторяющуюся задачу из профиля. Сотрудник выполняет её с ИИ, сверяет результат с рабочими требованиями и фиксирует ошибки, которые нужно научиться замечать."
    : "Возьмите вспомогательную задачу, например подготовку чек-листа. Сотрудник сравнивает предложенный ИИ вариант с рабочей инструкцией и отмечает, что нужно исправить.";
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
  return [...formData.presets, ...savedProfiles].find((profile) => profile.id === id);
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
    const profiles = comparisonSelects().map((select) => comparisonProfile(select.value));
    compareButton.disabled = true;
    const results = profiles.length === 2
      ? await post("/compare", { left: profiles[0].values, right: profiles[1].values }, controller.signal)
      : await Promise.all(profiles.map((profile) => post("/predict", profile.values, controller.signal)));
    compareResult.replaceChildren(...profiles.map((profile, index) => comparisonEntry(profile, results[index])));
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
  savedProfiles = restoreProfiles();
  renderProfiles();
  profileSearch.disabled = false;
  profileSearch.addEventListener("input", filterProfiles);
  renderFields();
  addComparisonProfile();
  addComparisonProfile();
  newProfileButton.disabled = false;
  addComparisonButton.disabled = false;
  await selectProfile(formData.presets[0]);
}

profileForm.addEventListener("input", () => {
  assessmentRequest?.abort();
  changed = true;
  assessButton.disabled = false;
  resetButton.disabled = false;
  byId("result-profile").textContent = "Профиль изменён · пересчитайте оценку";
  showError(profileError);
  showError(profileMessage);
});

profileForm.addEventListener("submit", (event) => { event.preventDefault(); assess(); });
addComparisonButton.addEventListener("click", () => {
  const select = addComparisonProfile();
  clearComparison();
  select.focus();
});
compareForm.addEventListener("change", clearComparison);
compareForm.addEventListener("submit", (event) => { event.preventDefault(); runComparison(); });
resetButton.addEventListener("click", () => selectProfile(currentPreset));
newProfileButton.addEventListener("click", () => {
  selectProfile({ id: null, name: "", values: {}, custom: true });
  profileNameInput.scrollIntoView({ block: "nearest" });
});
saveProfileButton.addEventListener("click", saveProfile);
deleteProfileButton.addEventListener("click", deleteProfile);

document.querySelectorAll('nav a[href^="#"]').forEach((link) => {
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
