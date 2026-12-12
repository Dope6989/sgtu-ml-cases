const groups = [
  ["Первый семестр", {
    sem1_gpa: "Средний балл первого семестра",
    sem1_credits_passed_pct: "Выполнение учебного плана, %",
    attendance_pct: "Посещаемость, %",
    study_hours_week: "Самостоятельная учёба, ч/нед.",
    lms_logins_week: "Входы в систему обучения, раз/нед.",
    ai_tool_hours_week: "Использование ИИ для учёбы, ч/нед."
  }],
  ["Поступление", {
    program: "Учебная программа",
    age_at_enrollment: "Возраст при поступлении",
    gender: "Пол",
    high_school_gpa: "Средний школьный балл",
    admission_score: "Вступительный балл",
    international: "Иностранный студент",
    first_generation: "Первый в семье, кто учится в вузе"
  }],
  ["Обстоятельства студента", {
    stress_index: "Индекс стресса",
    commute_km: "Расстояние до вуза, км",
    part_time_job_hours: "Оплачиваемая работа, ч/нед.",
    financial_aid_usd_k: "Финансовая помощь, ₽",
    scholarship: "Стипендия",
    tuition_debt: "Просрочка оплаты"
  }]
];

const labels = Object.assign({}, ...groups.map(([, fields]) => fields));
const binaryFields = new Set(["international", "first_generation", "scholarship", "tuition_debt"]);
const localizedCategories = {
  gender: { Female: "Женский", Male: "Мужской" },
  program: {
    "Arts & Humanities": "Искусство и гуманитарные науки",
    Business: "Бизнес",
    "Computer Science": "Компьютерные науки",
    Education: "Педагогика",
    Engineering: "Инженерия",
    "Health Sciences": "Науки о здоровье",
    Law: "Право",
    "Natural Sciences": "Естественные науки"
  }
};

const instituteLabels = {
  "ИнПИТ": "ИнПИТ — Институт прикладных информационных технологий и коммуникаций",
  "ИММТ": "ИММТ — Институт машиностроения, материаловедения и транспорта",
  "СЭИ": "СЭИ — Социально-экономический институт",
};

const institutes = {
  "ИнПИТ": {
    "ПИНФ — Прикладная информатика": "Computer Science",
    "ПИНЖ — Программная инженерия": "Computer Science",
    "ИФСТ — Информационные системы и технологии": "Computer Science",
    "ИВЧТ — Информатика и вычислительная техника": "Computer Science",
    "РКЛМ — Реклама и связи с общественностью": "Arts & Humanities",
  },
  "ИММТ": {
    "МНСТ — Машиностроение": "Engineering",
    "МХРТ — Мехатроника и робототехника": "Engineering",
    "ТТПР — Технология транспортных процессов": "Engineering",
  },
  "СЭИ": {
    "МЕНЖ — Менеджмент": "Business",
    "Экономика": "Business",
    "Психология": "Education",
    "ЭБЗ — Экономическая безопасность": "Law",
  },
};

const regular = {
  program: "Computer Science", age_at_enrollment: 19, gender: "Female",
  high_school_gpa: 3.2, admission_score: 78, international: 0, first_generation: 0,
  scholarship: 1, sem1_gpa: 3.3, sem1_credits_passed_pct: 92, attendance_pct: 92,
  study_hours_week: 14, lms_logins_week: 8, ai_tool_hours_week: 1.5,
  stress_index: 4, commute_km: 8, part_time_job_hours: 5, financial_aid_usd_k: 5, tuition_debt: 0
};
const profiles = {
  support: {
    name: "Мария Соколова", initials: "МС", avatar: "avatar-blue", subtitle: "ИнПИТ · ПИНФ",
    values: {
      ...regular, scholarship: 0, sem1_gpa: 1.25, sem1_credits_passed_pct: 48, attendance_pct: 57,
      study_hours_week: 3, stress_index: 8, part_time_job_hours: 24, tuition_debt: 1
    }
  },
  regular: { name: "Анна Волкова", initials: "АВ", avatar: "avatar-teal", subtitle: "ИнПИТ · ПИНЖ", values: regular },
  engineering: {
    name: "Артём Орлов", initials: "АО", avatar: "avatar-blue", subtitle: "ИММТ · МНСТ",
    values: { ...regular, program: "Engineering", gender: "Male", sem1_gpa: 2.2, attendance_pct: 72, sem1_credits_passed_pct: 65, commute_km: 23, stress_index: 7 }
  },
  business: {
    name: "Полина Смирнова", initials: "ПС", avatar: "avatar-teal", subtitle: "СЭИ · МЕНЖ",
    values: { ...regular, program: "Business", scholarship: 0, part_time_job_hours: 16, stress_index: 6, sem1_gpa: 2.15, attendance_pct: 73, sem1_credits_passed_pct: 66 }
  },
  education: {
    name: "Елена Морозова", initials: "ЕМ", avatar: "avatar-blue", subtitle: "СЭИ · Психология",
    values: { ...regular, program: "Education", first_generation: 1, sem1_gpa: 1.9, sem1_credits_passed_pct: 56, attendance_pct: 65, stress_index: 7 }
  },
  law: {
    name: "Даниил Козлов", initials: "ДК", avatar: "avatar-teal", subtitle: "СЭИ · ЭБЗ",
    values: { ...regular, program: "Law", gender: "Male", tuition_debt: 1, stress_index: 7, sem1_gpa: 1.9, sem1_credits_passed_pct: 55, attendance_pct: 65 }
  }
};

const byId = id => document.getElementById(id);
const profileList = byId("profile-buttons");
const addStudent = byId("add-student");
const deleteStudent = byId("delete-student");
const studentNameField = byId("student-name-field");
const studentNameInput = byId("new-student-name");
const studentStorageKey = "sgtu-custom-students";
const RUB_PER_THOUSAND_USD = 90_000;
const form = byId("profile-form");
const formMessage = byId("form-message");
const calculate = byId("calculate");
const reset = byId("reset");
const riskPanel = byId("risk-panel");
const riskResult = byId("risk-result");
const riskScore = byId("risk-score");
const riskStatus = byId("risk-status");
const riskMeter = byId("risk-meter");
const riskMessage = byId("risk-message");
const retry = byId("retry");
const planStorageKey = "sgtu-demo-support-plans";
const number = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });

let activeProfile = "support";
let displayedValues = profiles[activeProfile].values;
let pendingPrediction;
let formReady = false;
let formUnavailable = false;
let creatingStudent = false;
let modelPrograms = new Set();
function readPlans() {
  try {
    const saved = JSON.parse(localStorage.getItem(planStorageKey) ?? "{}");
    return saved && typeof saved === "object" && !Array.isArray(saved) ? saved : {};
  } catch {
    return {};
  }
}

function showFormMessage(message, error = false) {
  formMessage.textContent = message;
  formMessage.hidden = !message;
  formMessage.dataset.error = String(error);
}

function renderMetric(id, value, max, unit) {
  const suffix = document.createElement("span");
  suffix.className = "unit";
  suffix.textContent = unit;
  if (value == null) {
    byId(id).textContent = "—";
    byId(id + "-bar").style.width = "0%";
    return;
  }
  byId(id).replaceChildren(number.format(value), suffix);
  byId(id + "-bar").style.width = (value / max * 100) + "%";
}

function renderProfile(values, subtitle = profiles[activeProfile].subtitle) {
  const { name, initials, avatar } = profiles[activeProfile];
  const photo = byId("student-avatar");
  photo.textContent = initials;
  photo.className = "avatar student-avatar " + avatar;
  byId("student-name").textContent = name;
  const program = subtitle === "Мой профиль"
    ? localizedCategories.program[values.program] ?? values.program ?? ""
    : subtitle;
  byId("student-program").textContent = program ? program + " · 1-й семестр" : "1-й семестр";
  renderMetric("attendance", values.attendance_pct, 100, "%");
  renderMetric("gpa", values.sem1_gpa, 4, " / 4");
  renderMetric("credits", values.sem1_credits_passed_pct, 100, "%");
  const amount = (value, unit = "") => value == null ? "—" : number.format(value) + unit;
  const yesNo = (value) => value == null ? "—" : value ? "Есть" : "Нет";
  byId("student-age").textContent = amount(values.age_at_enrollment);
  byId("student-admission").textContent = amount(values.admission_score, " / 100");
  byId("student-study").textContent = amount(values.study_hours_week, " ч/нед.");
  byId("student-work").textContent = amount(values.part_time_job_hours, " ч/нед.");
  byId("student-commute").textContent = amount(values.commute_km, " км");
  byId("student-scholarship").textContent = yesNo(values.scholarship);
  byId("debt").textContent = yesNo(values.tuition_debt);
  byId("stress").textContent = amount(values.stress_index, " из 10");
  const education = profiles[activeProfile].admission?.education;
  byId("student-education").textContent = education ?? "";
  byId("student-education").parentElement.hidden = !education;
}

function applyFormValues(values) {
  const profile = profiles[activeProfile];
  const [demoInstitute, demoDirection] = (profile.subtitle ?? "").split(" · ");
  const admission = profile.admission ?? {};
  const institute = form.elements.namedItem("institute");
  const direction = form.elements.namedItem("direction");
  institute.value = admission.institute ?? (Object.hasOwn(institutes, demoInstitute) ? demoInstitute : "");
  updateDirections(institute, direction);
  direction.value = admission.direction ?? [...direction.options].find(
    ({ value }) => value.split(" — ")[0] === demoDirection
  )?.value ?? "";
  form.elements.namedItem("education").value = admission.education ?? "";
  for (const name of Object.keys(labels)) {
    if (name === "program") continue;
    const value = values[name];
    form.elements.namedItem(name).value = name === "high_school_gpa" && value != null
      ? admission.schoolGrade ?? Math.max(2, Math.round(value * 125) / 100)
      : name === "financial_aid_usd_k" && value != null ? value * RUB_PER_THOUSAND_USD : value ?? "";
  }
}

function programLabel({ institute, direction }) {
  return [institute, direction?.split(" — ")[0]].filter(Boolean).join(" · ") || "Мой профиль";
}

function studentProfile(name, values, admission = {}) {
  const initials = name.trim().split(/\s+/).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
  const subtitle = programLabel(admission);
  return { name, initials, avatar: "avatar-blue", subtitle, values, admission };
}

function restoreStudents() {
  try {
    const saved = JSON.parse(localStorage.getItem(studentStorageKey) ?? "{}");
    for (const [key, profile] of Object.entries(saved ?? {})) {
      if (key.startsWith("own-") && typeof profile?.name === "string" && profile.name.trim()
        && profile.values && typeof profile.values === "object" && !Array.isArray(profile.values)) {
        profiles[key] = studentProfile(profile.name, profile.values, profile.admission ?? {});
      }
    }
  } catch {
    return;
  }
}

function renderProfileButtons() {
  profileList.replaceChildren(...Object.entries(profiles).map(([key, profile]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "profile-button";
    button.dataset.profile = key;
    button.setAttribute("aria-pressed", String(key === activeProfile));
    const avatar = document.createElement("span");
    avatar.className = `avatar ${profile.avatar}`;
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = profile.initials;
    const copy = document.createElement("span");
    copy.className = "profile-button-copy";
    const name = document.createElement("strong");
    name.textContent = profile.name;
    const subtitle = document.createElement("small");
    subtitle.textContent = profile.subtitle;
    copy.append(name, subtitle);
    const arrow = document.createElement("span");
    arrow.className = "profile-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "›";
    button.append(avatar, copy, arrow);
    return button;
  }));
}

function setCreatingStudent(enabled) {
  creatingStudent = enabled;
  studentNameField.hidden = !enabled;
  studentNameInput.disabled = !enabled;
  studentNameInput.required = enabled;
  calculate.textContent = enabled ? "Сохранить студента" : activeProfile.startsWith("own-") ? "Сохранить изменения" : "Обновить оценку";
  reset.textContent = enabled ? "Отмена" : "Вернуть исходные данные";
  byId("parameters-title").textContent = enabled ? "Анкета нового студента" : "Анкета студента";
  byId("form-intro").textContent = enabled
    ? "Заполните анкету. Сохранённые профили доступны в этом браузере."
    : "Измените значения профиля, чтобы проверить, как меняется оценка.";
}

function showStudentListMessage(message = "") {
  const status = byId("student-list-message");
  status.textContent = message;
  status.hidden = !message;
}

function removeStudent() {
  const key = activeProfile;
  if (!key.startsWith("own-")) return;
  const { name } = profiles[key];
  if (!window.confirm(`Удалить профиль «${name}» из этого браузера?`)) return;

  const remaining = Object.fromEntries(Object.entries(profiles).filter(
    ([id]) => id.startsWith("own-") && id !== key
  ));
  try {
    localStorage.setItem(studentStorageKey, JSON.stringify(remaining));
  } catch {
    showStudentListMessage("Браузер не смог удалить профиль.");
    return;
  }

  delete profiles[key];
  const remainingPlans = Object.fromEntries(Object.entries(readPlans()).filter(([id]) => !id.startsWith(`${key}/`)));
  let message = "Профиль удалён.";
  try {
    localStorage.setItem(planStorageKey, JSON.stringify(remainingPlans));
  } catch {
    message = "Профиль удалён. Браузер не смог очистить сохранённый план.";
  }
  openProfile("support");
  renderProfileButtons();
  showStudentListMessage(message);
  profileList.querySelector('[aria-pressed="true"]')?.focus();
}

function openProfile(key) {
  activeProfile = key;
  deleteStudent.hidden = !key.startsWith("own-");
  showStudentListMessage();
  setCreatingStudent(false);
  displayedValues = profiles[key].values;
  for (const button of profileList.querySelectorAll("[data-profile]")) {
    button.setAttribute("aria-pressed", String(button.dataset.profile === key));
  }
  renderProfile(displayedValues);
  if (formReady) applyFormValues(displayedValues);
  if (!formUnavailable) showFormMessage("");
  calculateRisk(displayedValues);
}

function renderPrediction(prediction) {
  const percent = prediction.score * 100;
  const high = prediction.dropout === 1;
  riskPanel.style.setProperty("--risk-percent", percent + "%");
  const sign = document.createElement("span");
  sign.textContent = "%";
  riskScore.replaceChildren(number.format(percent), sign);
  riskStatus.textContent = high ? "Повышенный риск" : "Низкий риск";
  riskStatus.hidden = false;
  byId("risk-bar").style.width = percent + "%";
  riskMeter.setAttribute("aria-valuenow", percent.toFixed(2));
  riskMeter.setAttribute("aria-valuetext", number.format(percent) + " %");
  riskMeter.hidden = false;
  riskMessage.textContent = high
    ? "Стоит предложить встречу и обсудить, где нужна помощь."
    : "Поддержка доступна, если студент хочет обсудить трудности.";
}

function missingProfileFields(values) {
  return Object.keys(labels).filter((name) => values[name] == null || values[name] === "");
}

function missingProfileMessage(fields) {
  const names = fields.slice(0, 4).map((name) => name === "program" ? "институт и направление" : labels[name]);
  const remaining = fields.length - names.length;
  return `Для расчёта заполните: ${names.join("; ")}${remaining > 0 ? ` (ещё ${remaining})` : ""}.`;
}

async function calculateRisk(values, submittedProgram) {
  pendingPrediction?.abort();
  const missing = missingProfileFields(values);
  if (missing.length) {
    pendingPrediction = null;
    riskPanel.style.removeProperty("--risk-percent");
    riskResult.setAttribute("aria-busy", "false");
    riskScore.textContent = "—";
    riskStatus.hidden = riskMeter.hidden = retry.hidden = true;
    riskMessage.textContent = missingProfileMessage(missing);
    calculate.disabled = !formReady;
    return;
  }
  const controller = new AbortController();
  pendingPrediction = controller;
  riskPanel.style.removeProperty("--risk-percent");
  riskResult.setAttribute("aria-busy", "true");
  riskScore.textContent = "—";
  riskStatus.hidden = riskMeter.hidden = retry.hidden = true;
  riskMessage.textContent = "Загружаем оценку…";
  calculate.disabled = true;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values),
      signal: controller.signal
    });
    const result = await response.json();
    if (controller.signal.aborted) return;

    if (response.status === 422) {
      const wrongFields = result.detail.map(error => labels[error.loc.at(-1)]).filter(Boolean);
      showFormMessage(wrongFields.length ? "Проверьте поля «" + wrongFields.join("», «") + "»." : "Проверьте значения в анкете.", true);
      riskMessage.textContent = "Для расчёта проверьте данные анкеты.";
      return;
    }
    if (!response.ok) throw new Error("Сбой расчёта");

    displayedValues = values;
    renderProfile(values, submittedProgram);
    renderPrediction(result);
    if (submittedProgram) showFormMessage("Показатели и оценка обновлены.");
  } catch {
    if (controller.signal.aborted) return;
    riskMessage.textContent = "Не удалось получить оценку.";
    retry.hidden = false;
    retry.onclick = () => calculateRisk(values, submittedProgram);
    if (submittedProgram) showFormMessage("Не удалось обновить оценку. Попробуйте ещё раз.", true);
  } finally {
    if (pendingPrediction === controller) {
      pendingPrediction = null;
      riskResult.setAttribute("aria-busy", "false");
      calculate.disabled = !formReady;
    }
  }
}

function labelledField(text, field) {
  const label = document.createElement("label");
  label.append(text, field);
  return label;
}

function updateDirections(institute, direction) {
  direction.replaceChildren(new Option("", ""));
  for (const name of Object.keys(institutes[institute.value] ?? {})) {
    direction.add(new Option(name, name));
  }
}

function appendAdmissionFields(grid) {
  const institute = document.createElement("select");
  institute.name = "institute";
  institute.add(new Option("", ""));
  for (const [name, label] of Object.entries(instituteLabels)) institute.add(new Option(label, name));
  const direction = document.createElement("select");
  direction.name = "direction";
  updateDirections(institute, direction);
  institute.addEventListener("change", () => updateDirections(institute, direction));
  const education = document.createElement("input");
  education.name = "education";
  education.type = "text";
  education.maxLength = 100;
  education.placeholder = "Например, колледж или второе высшее";
  grid.append(labelledField("Институт", institute), labelledField("Направление", direction),
    labelledField("Предыдущее образование", education));
}

function createFormGroup(title, definitions, fields, categories) {
  const group = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = title;
  const grid = document.createElement("div");
  grid.className = "form-grid";

  for (const [name, labelText] of Object.entries(definitions)) {
    if (name === "program") {
      appendAdmissionFields(grid);
      continue;
    }
    const label = document.createElement("label");
    label.textContent = labelText;
    let field;

    if (categories[name] || binaryFields.has(name)) {
      field = document.createElement("select");
      const options = binaryFields.has(name)
        ? [["Нет", 0], ["Да", 1]]
        : categories[name].filter((value) => name !== "gender" || ["Female", "Male"].includes(value))
          .map(value => [localizedCategories[name]?.[value] ?? value, value]);
      field.add(new Option("", ""));
      for (const [text, value] of options) field.add(new Option(text, value));
    } else {
      const schema = fields[name];
      field = document.createElement("input");
      field.type = "number";
      field.step = schema.type === "integer" ? "1" : "any";
      if (schema.minimum !== undefined) field.min = schema.minimum;
      if (schema.maximum !== undefined) field.max = schema.maximum;
      if (name === "high_school_gpa") {
        field.min = 2;
        field.max = 5;
        field.step = "any";
      }
    }

    field.name = name;
    label.append(field);
    grid.append(label);
  }

  group.append(legend, grid);
  return group;
}

async function setupForm() {
  const response = await fetch("/form-options");
  if (!response.ok) throw new Error("Анкета недоступна");
  const { fields, categories } = await response.json();
  modelPrograms = new Set(categories.program);
  byId("form-fields").replaceChildren(
    ...groups.map(([title, definitions]) => createFormGroup(title, definitions, fields, categories))
  );
  applyFormValues(displayedValues);
  formReady = true;
  calculate.disabled = Boolean(pendingPrediction);
  reset.disabled = false;
  addStudent.disabled = false;
}

restoreStudents();
renderProfileButtons();
profileList.addEventListener("click", (event) => {
  const button = event.target.closest("[data-profile]");
  if (button && (button.dataset.profile !== activeProfile || creatingStudent)) openProfile(button.dataset.profile);
});
deleteStudent.addEventListener("click", removeStudent);
addStudent.addEventListener("click", () => {
  setCreatingStudent(true);
  for (const field of form.querySelectorAll("input, select")) field.value = "";
  updateDirections(form.elements.namedItem("institute"), form.elements.namedItem("direction"));
  const parameters = byId("parameters");
  parameters.open = true;
  showFormMessage("");
  studentNameInput.focus({ preventScroll: true });
  const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  requestAnimationFrame(() => parameters.scrollIntoView({ behavior, block: "start" }));
});
byId("form-link").addEventListener("click", () => { byId("parameters").open = true; });
byId("support-jump").addEventListener("click", (event) => {
  event.preventDefault();
  const routes = byId("routes");
  byId("routes-title").focus({ preventScroll: true });
  const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  routes.scrollIntoView({ behavior, block: "start" });
});
reset.addEventListener("click", () => {
  openProfile(activeProfile);
  showFormMessage("Исходные значения восстановлены.");
});
form.addEventListener("input", () => showFormMessage("Обновите оценку, чтобы применить изменения."));
form.addEventListener("submit", event => {
  event.preventDefault();
  const data = new FormData(form);
  const institute = data.get("institute");
  const direction = data.get("direction");
  const education = data.get("education").trim();
  const grade = data.get("high_school_gpa");
  const schoolGrade = grade === "" ? null : Number(grade);
  const legacyProgram = !creatingStudent && activeProfile.startsWith("own-") && !profiles[activeProfile].admission?.direction
    ? profiles[activeProfile].values.program
    : null;
  const program = institutes[institute]?.[direction] ?? (!institute && !direction ? legacyProgram : null);
  const values = {};
  for (const name of Object.keys(labels)) {
    const value = data.get(name);
    if (name === "program") {
      values[name] = modelPrograms.has(program) ? program : null;
    } else {
      values[name] = value === "" || value == null ? null : name === "gender" ? value : Number(value);
    }
  }
  values.high_school_gpa = schoolGrade == null ? null : schoolGrade * 0.8;
  if (values.financial_aid_usd_k != null) values.financial_aid_usd_k /= RUB_PER_THOUSAND_USD;
  const newName = creatingStudent ? studentNameInput.value.trim() : "";
  if (creatingStudent && !newName) {
    showFormMessage("Введите имя или псевдоним.", true);
    studentNameInput.focus();
    return;
  }
  const missing = missingProfileFields(values);
  if (creatingStudent || activeProfile.startsWith("own-")) {
    const key = creatingStudent ? `own-${globalThis.crypto?.randomUUID?.() ?? Date.now()}` : activeProfile;
    const name = creatingStudent ? newName : profiles[key].name;
    const profile = studentProfile(name, values, { institute, direction, education, schoolGrade });
    const saved = Object.fromEntries(Object.entries(profiles).filter(([id]) => id.startsWith("own-")));
    try {
      localStorage.setItem(studentStorageKey, JSON.stringify({ ...saved, [key]: profile }));
    } catch {
      showFormMessage("Браузер не смог сохранить профиль.", true);
      return;
    }
    profiles[key] = profile;
    openProfile(key);
    renderProfileButtons();
    showFormMessage(missing.length ? `Анкета сохранена. ${missingProfileMessage(missing)}` : "Анкета сохранена. Рассчитываем оценку…");
    return;
  }
  if (missing.length) {
    showFormMessage(missingProfileMessage(missing), true);
    return;
  }
  showFormMessage("Рассчитываем оценку…");
  calculateRisk(values, programLabel({ institute, direction }));
});

openProfile(activeProfile);
setupForm().catch(() => {
  formUnavailable = true;
  showFormMessage("Не удалось загрузить поля анкеты. Обновите страницу.", true);
});
