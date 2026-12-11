const groups = [
  ["Первый семестр", {
    sem1_gpa: "Средний балл первого семестра",
    sem1_credits_passed_pct: "Сданные кредиты, %",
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
    financial_aid_usd_k: "Финансовая помощь, тыс. USD",
    scholarship: "Стипендия",
    tuition_debt: "Просрочка оплаты"
  }]
];

const labels = Object.assign({}, ...groups.map(([, fields]) => fields));
const binaryFields = new Set(["international", "first_generation", "scholarship", "tuition_debt"]);
const localizedCategories = {
  gender: { Female: "Женский", Male: "Мужской", "Non-binary": "Небинарный" },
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

const regular = {
  program: "Computer Science", age_at_enrollment: 19, gender: "Female",
  high_school_gpa: 3.2, admission_score: 78, international: 0, first_generation: 0,
  scholarship: 1, sem1_gpa: 3.3, sem1_credits_passed_pct: 92, attendance_pct: 92,
  study_hours_week: 14, lms_logins_week: 8, ai_tool_hours_week: 1.5,
  stress_index: 4, commute_km: 8, part_time_job_hours: 5, financial_aid_usd_k: 5, tuition_debt: 0
};
const profiles = {
  support: {
    name: "Мария Соколова", initials: "МС", avatar: "avatar-blue",
    values: {
      ...regular, scholarship: 0, sem1_gpa: 1.25, sem1_credits_passed_pct: 48, attendance_pct: 57,
      study_hours_week: 3, stress_index: 8, part_time_job_hours: 24, tuition_debt: 1
    }
  },
  regular: { name: "Анна Волкова", initials: "АВ", avatar: "avatar-teal", values: regular }
};

const conversations = {
  study: {
    title: "Начало учебной консультации",
    prompt: "«Как прошёл семестр? Есть ли предмет, с которым сейчас труднее всего?»",
    next: "Вместе выберите один предмет и уточните сроки пересдачи или возможность встречи с тьютором."
  },
  payment: {
    title: "Начало разговора об оплате",
    prompt: "«Удобно ли тебе сейчас поговорить об оплате? Если хочешь, можем вместе узнать, какие есть варианты.»",
    next: "С согласия студента уточните условия рассрочки или материальной помощи у специалистов вуза."
  },
  wellbeing: {
    title: "Начало разговора о поддержке",
    prompt: "«Какая поддержка сейчас была бы для тебя полезна? Хочешь, я помогу связаться со службой поддержки студентов?»",
    next: "Уточните, какой формат консультации удобен студенту, и договоритесь о повторной встрече."
  }
};

const byId = id => document.getElementById(id);
const profileButtons = [...document.querySelectorAll("[data-profile]")];
const routeButtons = [...document.querySelectorAll("[data-route]")];
const form = byId("profile-form");
const formMessage = byId("form-message");
const calculate = byId("calculate");
const reset = byId("reset");
const riskPanel = byId("risk-panel");
const riskResult = byId("risk-result");
const riskScore = byId("risk-score");
const riskStatus = byId("risk-status");
const riskMeter = byId("risk-meter");
const riskThreshold = byId("risk-threshold");
const riskMessage = byId("risk-message");
const retry = byId("retry");
const planForm = byId("support-plan");
const planStatus = byId("plan-status");
const planDate = byId("plan-date");
const planMessage = byId("plan-message");
const planStorageKey = "sgtu-demo-support-plans";
const number = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });

let activeProfile = "support";
let displayedValues = profiles[activeProfile].values;
let pendingPrediction;
let formReady = false;
let formUnavailable = false;
const chosenRoutes = {};
const routeBadges = new Map(routeButtons.map((button) => {
  const badge = document.createElement("small");
  badge.className = "route-status";
  button.querySelector(".route-copy").append(badge);
  return [button.dataset.route, badge];
}));
let plans = readPlans();

function readPlans() {
  try {
    const saved = JSON.parse(localStorage.getItem(planStorageKey) ?? "{}");
    return saved && typeof saved === "object" && !Array.isArray(saved) ? saved : {};
  } catch {
    return {};
  }
}

function showPlanMessage(message = "") {
  planMessage.textContent = message;
  planMessage.hidden = !message;
}

function planKey(route) {
  return `${activeProfile}/${route}`;
}

function renderPlanBadges() {
  for (const [route, badge] of routeBadges) {
    const status = plans[planKey(route)]?.status;
    badge.textContent = [...planStatus.options].find((option) => option.value === status)?.textContent ?? "";
    badge.hidden = !badge.textContent;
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
  byId(id).replaceChildren(number.format(value), suffix);
  byId(id + "-bar").style.width = (value / max * 100) + "%";
}

function renderProfile(values) {
  const { name, initials, avatar } = profiles[activeProfile];
  const photo = byId("student-avatar");
  photo.textContent = initials;
  photo.className = "avatar student-avatar " + avatar;
  byId("student-name").textContent = name;
  const program = localizedCategories.program[values.program] ?? values.program;
  byId("student-program").textContent = program + " · 1-й семестр";
  renderMetric("attendance", values.attendance_pct, 100, "%");
  renderMetric("gpa", values.sem1_gpa, 4, " / 4");
  renderMetric("credits", values.sem1_credits_passed_pct, 100, "%");
  byId("debt").textContent = values.tuition_debt ? "Есть" : "Нет";
  byId("stress").textContent = number.format(values.stress_index) + " из 10";
}

function renderRoute() {
  const selected = chosenRoutes[activeProfile];
  for (const button of routeButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.route === selected));
  }
  byId("conversation").hidden = !selected;
  planForm.hidden = !selected;
  showPlanMessage();
  renderPlanBadges();
  if (!selected) return;

  const { title, prompt, next } = conversations[selected];
  byId("conversation-title").textContent = title;
  byId("conversation-prompt").textContent = prompt;
  byId("conversation-next").textContent = next;
  const plan = plans[planKey(selected)];
  planStatus.value = plan?.status ?? "planned";
  if (!planStatus.value) planStatus.value = "planned";
  planDate.value = plan?.date ?? "";
}

function applyFormValues(values) {
  for (const [name, value] of Object.entries(values)) {
    form.elements.namedItem(name).value = value;
  }
}

function openProfile(key) {
  activeProfile = key;
  displayedValues = profiles[key].values;
  for (const button of profileButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.profile === key));
  }
  renderProfile(displayedValues);
  renderRoute();
  if (formReady) applyFormValues(displayedValues);
  if (!formUnavailable) showFormMessage("");
  calculateRisk(displayedValues);
}

function renderPrediction(prediction) {
  const percent = prediction.score * 100;
  const threshold = prediction.threshold * 100;
  const high = prediction.dropout === 1;
  riskPanel.dataset.level = high ? "high" : "low";
  const sign = document.createElement("span");
  sign.textContent = "%";
  riskScore.replaceChildren(number.format(percent), sign);
  riskStatus.textContent = high ? "Повышенный риск" : "Низкий риск";
  riskStatus.hidden = false;
  byId("risk-bar").style.width = percent + "%";
  byId("risk-marker").style.left = threshold + "%";
  riskMeter.setAttribute("aria-valuenow", percent.toFixed(2));
  riskMeter.setAttribute("aria-valuetext", number.format(percent) + " %, порог " + number.format(threshold) + " %");
  riskMeter.hidden = false;
  riskThreshold.textContent = "Порог модели · " + number.format(threshold) + "%";
  riskThreshold.hidden = false;
  riskMessage.textContent = high
    ? "Стоит предложить встречу и обсудить, где нужна помощь."
    : "Поддержка доступна, если студент хочет обсудить трудности.";
}

async function calculateRisk(values, fromForm = false) {
  pendingPrediction?.abort();
  const controller = new AbortController();
  pendingPrediction = controller;
  delete riskPanel.dataset.level;
  riskResult.setAttribute("aria-busy", "true");
  riskScore.textContent = "—";
  riskStatus.hidden = riskMeter.hidden = riskThreshold.hidden = retry.hidden = true;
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
    renderProfile(values);
    renderPrediction(result);
    if (fromForm) showFormMessage("Показатели и оценка обновлены.");
  } catch {
    if (controller.signal.aborted) return;
    riskMessage.textContent = "Не удалось получить оценку.";
    retry.hidden = false;
    retry.onclick = () => calculateRisk(values, fromForm);
    if (fromForm) showFormMessage("Не удалось обновить оценку. Попробуйте ещё раз.", true);
  } finally {
    if (pendingPrediction === controller) {
      pendingPrediction = null;
      riskResult.setAttribute("aria-busy", "false");
      calculate.disabled = !formReady;
    }
  }
}

function createFormGroup(title, definitions, fields, categories) {
  const group = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = title;
  const grid = document.createElement("div");
  grid.className = "form-grid";

  for (const [name, labelText] of Object.entries(definitions)) {
    const label = document.createElement("label");
    label.textContent = labelText;
    let field;

    if (categories[name] || binaryFields.has(name)) {
      field = document.createElement("select");
      const options = binaryFields.has(name)
        ? [["Нет", 0], ["Да", 1]]
        : categories[name].map(value => [localizedCategories[name]?.[value] ?? value, value]);
      for (const [text, value] of options) field.add(new Option(text, value));
    } else {
      const schema = fields[name];
      field = document.createElement("input");
      field.type = "number";
      field.step = schema.type === "integer" ? "1" : "any";
      if (schema.minimum !== undefined) field.min = schema.minimum;
      if (schema.maximum !== undefined) field.max = schema.maximum;
    }

    field.name = name;
    field.required = true;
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
  byId("form-fields").replaceChildren(
    ...groups.map(([title, definitions]) => createFormGroup(title, definitions, fields, categories))
  );
  applyFormValues(displayedValues);
  formReady = true;
  calculate.disabled = Boolean(pendingPrediction);
  reset.disabled = false;
}

for (const button of profileButtons) {
  button.disabled = false;
  button.addEventListener("click", () => {
    if (button.dataset.profile !== activeProfile) openProfile(button.dataset.profile);
  });
}
for (const button of routeButtons) {
  button.addEventListener("click", () => {
    const route = button.dataset.route;
    chosenRoutes[activeProfile] = chosenRoutes[activeProfile] === route ? undefined : route;
    renderRoute();
    if (chosenRoutes[activeProfile]) byId("conversation").scrollIntoView({ block: "nearest" });
  });
}

byId("form-link").addEventListener("click", () => { byId("parameters").open = true; });
planForm.addEventListener("input", () => showPlanMessage());
planForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const route = chosenRoutes[activeProfile];
  if (!route) return;
  const updated = { ...plans, [planKey(route)]: { status: planStatus.value, date: planDate.value } };
  try {
    localStorage.setItem(planStorageKey, JSON.stringify(updated));
    plans = updated;
    renderPlanBadges();
    showPlanMessage("План сохранён в этом браузере.");
  } catch {
    showPlanMessage("Браузер не смог сохранить план.");
  }
});
document.querySelector('nav a[href="#about"]').addEventListener("click", () => { byId("about").open = true; });
reset.addEventListener("click", () => {
  openProfile(activeProfile);
  showFormMessage("Исходные значения восстановлены.");
});
form.addEventListener("input", () => showFormMessage("Обновите оценку, чтобы применить изменения."));
form.addEventListener("submit", event => {
  event.preventDefault();
  const values = {};
  for (const [name, value] of new FormData(form)) {
    values[name] = Object.hasOwn(localizedCategories, name) ? value : Number(value);
  }
  showFormMessage("Рассчитываем оценку…");
  calculateRisk(values, true);
});

openProfile(activeProfile);
setupForm().catch(() => {
  formUnavailable = true;
  showFormMessage("Не удалось загрузить поля анкеты. Обновите страницу.", true);
});
