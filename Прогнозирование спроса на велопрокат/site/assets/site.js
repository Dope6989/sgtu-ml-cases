const byId = (id) => document.getElementById(id);
const selectorA = byId("day-a");
const comparisonDays = byId("comparison-days");
const customDate = byId("custom-date");
const customTemperature = byId("custom-temperature");
const customRain = byId("custom-rain");
const dateFormat = new Intl.DateTimeFormat("ru-RU", { dateStyle: "long", timeZone: "UTC" });
const weekdayFormat = new Intl.DateTimeFormat("ru-RU", { weekday: "long", timeZone: "UTC" });
const customStatus = byId("custom-status");
const STORAGE_KEY = "sgtu-bike-custom-days";
const dayType = byId("day-type");
const weatherFilter = byId("day-weather");
const hourInput = byId("hour");
const chart = byId("chart");
const guide = byId("chart-guide");
const tooltip = byId("chart-tooltip");
const context = chart.getContext("2d");
const theme = getComputedStyle(document.documentElement);
const colors = ["--forecast-primary", "--forecast-secondary"].map((name) => theme.getPropertyValue(name).trim());
const format = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 });
const cache = new Map();
let forecasts = [];
let activeRequest;
let plot;
let calendar = [];
let customDays = [];

const time = (hour) => `${String(hour).padStart(2, "0")}:00`;
const inputNumber = new Intl.NumberFormat("ru-RU", { maximumSignificantDigits: 17 });
function dayName(day) {
  if (!day.name) return `День ${day.day} · ${day.weekday.toLowerCase()}`;
  if (!Number.isFinite(day.inputTemperature) || !Number.isFinite(day.inputRain)) {
    return `${day.name} · ориентир №${day.day}`;
  }
  const rain = day.inputRain === 0 ? "без дождя" : `${inputNumber.format(day.inputRain)} мм осадков`;
  return `${day.name} · ${inputNumber.format(day.inputTemperature)} °C · ${rain}`;
}
const seriesColor = (index) => colors[index] ?? `hsl(${(17 + index * 137.508) % 360} 56% 40%)`;
const comparisonSelectors = () => [...comparisonDays.querySelectorAll("select")];

function filterDays(preferred = selectorA.value) {
  const matching = calendar.filter((day) => {
    const rest = day.holiday || ["Суббота", "Воскресенье"].includes(day.weekday);
    const wet = day.rain_mm > 0;
    return (dayType.value === "any" || rest === (dayType.value === "rest"))
      && (weatherFilter.value === "any" || wet === (weatherFilter.value === "wet"));
  });
  selectorA.replaceChildren(...matching.map((day) => new Option(dayName(day), day.day)));
  selectorA.disabled = matching.length === 0;
  if (matching.some((day) => String(day.day) === String(preferred))) selectorA.value = preferred;
  byId("day-count").textContent = `Найдено дней · ${matching.length}`;
}

function fillComparisonSelect(select, selected) {
  select.replaceChildren(...[...calendar, ...customDays].map((day) => new Option(dayName(day), day.id ?? day.day)));
  if ([...select.options].some((option) => option.value === selected)) select.value = selected;
}

function addComparisonDay(value) {
  const row = document.createElement("div");
  row.className = "comparison-day";
  const label = document.createElement("label");
  label.textContent = "День для сравнения";
  const select = document.createElement("select");
  fillComparisonSelect(select, value);
  label.append(select);
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "button secondary";
  remove.textContent = "Убрать";
  remove.addEventListener("click", () => {
    row.remove();
    byId("add-day").focus();
    update();
  });
  select.addEventListener("change", update);
  row.append(label, remove);
  comparisonDays.append(row);
  return select;
}

function findForecastDay(date, temperature, rain) {
  const weekday = weekdayFormat.format(date);
  const weekend = ["суббота", "воскресенье"].includes(weekday);
  const wet = rain > 0;
  let best;
  let bestScore = Infinity;
  for (const candidate of calendar) {
    if (!candidate.open_hours || candidate.holiday) continue;
    const candidateWeekday = candidate.weekday.toLowerCase();
    const candidateWeekend = ["суббота", "воскресенье"].includes(candidateWeekday);
    if (candidateWeekend !== weekend || (candidate.rain_mm > 0) !== wet) continue;
    const score = Math.abs(candidate.temperature_c - temperature)
      + 4 * Math.abs(Math.log1p(candidate.rain_mm) - Math.log1p(rain))
      + (candidateWeekday === weekday ? 0 : 1);
    if (score < bestScore) {
      best = candidate;
      bestScore = score;
    }
  }
  return best;
}

function saveCustomDay() {
  const date = customDate.valueAsDate;
  const temperature = customTemperature.valueAsNumber;
  const rain = customRain.valueAsNumber;
  for (const input of [customDate, customTemperature, customRain]) {
    if (!input.reportValidity()) return;
  }
  const base = findForecastDay(date, temperature, rain);
  if (!base) {
    customStatus.textContent = "В календаре нет рабочего дня с такими условиями.";
    return;
  }
  const name = dateFormat.format(date);
  const existing = customDays.find((day) => day.name === name && day.day === base.day
    && day.inputTemperature === temperature && day.inputRain === rain);
  const day = existing ?? {
    id: `custom-${crypto.randomUUID()}`, day: base.day, name,
    inputTemperature: temperature, inputRain: rain,
  };
  if (!existing) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify([...customDays, day]));
      customDays.push(day);
    } catch {
      customStatus.textContent = "Браузер не смог сохранить прогноз.";
      return;
    }
  }
  for (const select of comparisonSelectors()) fillComparisonSelect(select, select.value);
  if (!comparisonSelectors().some((select) => select.value === day.id)) addComparisonDay(day.id);
  customStatus.textContent = `День-ориентир: ${dayName(base)}, ${format.format(base.temperature_c)} °C, ${format.format(base.rain_mm)} мм осадков.`;
  update();
}

function hourAt(x) {
  const hour = Math.round(23 * (x - plot.left) / (plot.right - plot.left));
  return Math.max(0, Math.min(23, hour));
}

function showTooltip(event) {
  if (!plot || !forecasts.length || event.pointerType === "touch") return;
  const bounds = chart.getBoundingClientRect();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  const hour = hourAt(x);
  guide.style.left = `${Math.max(plot.left, Math.min(plot.right, x))}px`;
  guide.hidden = false;
  if (tooltip.hidden || tooltip.dataset.hour !== String(hour)) {
    tooltip.dataset.hour = hour;
    const heading = document.createElement("strong");
    heading.textContent = time(hour);
    const rows = forecasts.map((day) => {
      const row = document.createElement("p");
      const value = document.createElement("strong");
      value.textContent = integer.format(day.hours[hour].predicted_rentals);
      row.append(forecasts.length === 1 ? "Аренд за час" : `${dayName(day)} · аренд`, value);
      return row;
    });
    tooltip.replaceChildren(heading, ...rows);
    tooltip.hidden = false;
  }
  const gap = 12;
  const { offsetWidth: width, offsetHeight: height } = tooltip;
  const left = x + gap + width <= bounds.width ? x + gap : x - gap - width;
  const top = y + gap + height <= bounds.height ? y + gap : y - gap - height;
  tooltip.style.left = `${Math.max(0, left)}px`;
  tooltip.style.top = `${Math.max(0, top)}px`;
}

function hideHover() {
  guide.hidden = true;
  tooltip.hidden = true;
}

async function get(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error("Прогноз не загрузился. Повторите выбор дня.");
  return response.json();
}

async function getForecast(day, signal) {
  if (cache.has(day)) return cache.get(day);
  const forecast = await get(`/forecast/${day}`, signal);
  cache.set(day, forecast);
  return forecast;
}

function renderSummaries() {
  const cards = forecasts.map((day, index) => {
    const card = byId("summary-template").content.firstElementChild.cloneNode(true);
    card.style.setProperty("--series", seriesColor(index));
    const total = day.hours.reduce((sum, hour) => sum + hour.predicted_rentals, 0);
    const peak = day.hours.reduce((best, hour) => hour.predicted_rentals > best.predicted_rentals ? hour : best);
    card.querySelector("h3").textContent = dayName(day);
    card.querySelector(".daily").textContent = integer.format(total);
    card.querySelector(".peak").textContent = day.open_hours ? `${time(peak.hour)} · ${integer.format(peak.predicted_rentals)}` : "Закрыто";
    const weather = `${format.format(day.temperature_c)} °C в среднем · ${format.format(day.rain_mm)} мм осадков`;
    const reference = day.isAnalog ? `Ориентир: день ${day.day} · ` : "";
    card.querySelector(".weather").textContent = `${reference}${weather} · ${day.open_hours} ч работы${day.holiday ? " · праздник" : ""}`;
    return card;
  });
  byId("summaries").replaceChildren(...cards);
  byId("legend").replaceChildren(...forecasts.map((day, index) => {
    const label = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = "swatch";
    swatch.style.backgroundColor = seriesColor(index);
    label.append(swatch, dayName(day));
    return label;
  }));
}

function drawChart() {
  if (!forecasts.length || chart.clientWidth === 0) return;
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  chart.width = Math.round(width * ratio);
  chart.height = Math.round(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  const styles = getComputedStyle(chart);
  const area = {
    left: parseFloat(styles.getPropertyValue("--plot-start")),
    right: width - parseFloat(styles.getPropertyValue("--plot-end")),
    top: parseFloat(styles.getPropertyValue("--plot-top")),
    bottom: height - parseFloat(styles.getPropertyValue("--plot-bottom")),
  };
  plot = area;
  const maximum = Math.max(100, ...forecasts.flatMap((day) => day.hours.map((hour) => hour.predicted_rentals)));
  const step = Math.ceil(maximum / 400) * 100;
  const x = (hour) => area.left + (area.right - area.left) * hour / 23;
  const y = (value) => area.bottom - (area.bottom - area.top) * value / (step * 4);
  context.font = "11px system-ui";
  context.fillStyle = theme.getPropertyValue("--muted").trim();
  context.strokeStyle = theme.getPropertyValue("--line").trim();
  context.lineWidth = 1;
  context.textAlign = "right";
  for (let tick = 0; tick <= 4; tick++) {
    const level = y(tick * step);
    context.beginPath();
    context.moveTo(area.left, level);
    context.lineTo(area.right, level);
    context.stroke();
    context.fillText(integer.format(tick * step), area.left - 5, level + 4);
  }
  context.textAlign = "center";
  for (const hour of [0, 4, 8, 12, 16, 20, 23]) context.fillText(time(hour), x(hour), height - 5);
  forecasts.forEach((day, index) => {
    context.strokeStyle = seriesColor(index);
    context.lineWidth = 2.5;
    context.lineJoin = "round";
    context.beginPath();
    day.hours.forEach((hour, point) => {
      const position = [x(hour.hour), y(hour.predicted_rentals)];
      if (point === 0) context.moveTo(...position);
      else context.lineTo(...position);
    });
    context.stroke();
  });
  const selected = Number(hourInput.value);
  forecasts.forEach((day, index) => {
    context.fillStyle = seriesColor(index);
    context.strokeStyle = theme.getPropertyValue("--surface").trim();
    context.lineWidth = 2;
    context.beginPath();
    context.arc(x(selected), y(day.hours[selected].predicted_rentals), 5, 0, 2 * Math.PI);
    context.fill();
    context.stroke();
  });
}

function renderHour() {
  const selected = Number(hourInput.value);
  byId("hour-control").style.setProperty("--hour-position", `${selected / 23 * 100}%`);
  byId("hour-value").textContent = time(selected);
  hourInput.setAttribute("aria-valuetext", time(selected));
  byId("hour-readout").replaceChildren(...forecasts.map((day) => {
    const hour = day.hours[selected];
    const line = document.createElement("p");
    const result = document.createElement("strong");
    result.textContent = `${dayName(day)} · ${integer.format(hour.predicted_rentals)} аренд`;
    line.append(result, `${hour.open ? "Прокат открыт" : "Прокат закрыт"} · ${format.format(hour.temperature_c)} °C · ${format.format(hour.rain_mm)} мм осадков`);
    return line;
  }));
  drawChart();
}

function renderTable() {
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Час", ...forecasts.map((day) => `${dayName(day)}, аренд`)]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = label;
    head.append(cell);
  }
  const body = table.createTBody();
  for (const hour of forecasts[0].hours) {
    const row = body.insertRow();
    row.insertCell().textContent = time(hour.hour);
    for (const day of forecasts) {
      const item = day.hours[hour.hour];
      row.insertCell().textContent = item.open ? integer.format(item.predicted_rentals) : "Закрыто";
    }
  }
  byId("hour-table").replaceChildren(table);
}

async function update() {
  activeRequest?.abort();
  const selected = [...new Set([selectorA.value, ...comparisonSelectors().map((select) => select.value)].filter(Boolean))];
  if (!selected.length) {
    resetChart("Для этих условий дней нет. Измените фильтры.");
    return;
  }
  const controller = new AbortController();
  activeRequest = controller;
  byId("status").textContent = "Загружаем прогноз…";
  try {
    const requested = new Map();
    const results = await Promise.all(selected.map(async (id) => {
      const own = customDays.find((day) => day.id === id);
      const key = own ? String(own.day) : id;
      if (!requested.has(key)) requested.set(key, getForecast(key, controller.signal));
      const forecast = await requested.get(key);
      if (!own) return forecast;
      const { name, inputTemperature, inputRain } = own;
      return { ...forecast, name, inputTemperature, inputRain, isAnalog: true };
    }));
    if (controller.signal.aborted) return;
    forecasts = results;
    hideHover();
    renderSummaries();
    byId("chart-content").hidden = false;
    byId("data-panel").hidden = false;
    byId("status").textContent = comparisonSelectors().length && selected.length === 1 ? "Для сравнения выберите другой день." : "";
    renderHour();
    renderTable();
  } catch (error) {
    if (error.name === "AbortError") return;
    resetChart("Прогноз не загрузился. Смените день или обновите страницу.");
  }
}

function resetChart(message) {
  forecasts = [];
  hideHover();
  byId("summaries").replaceChildren();
  byId("chart-content").hidden = true;
  byId("data-panel").hidden = true;
  byId("status").textContent = message;
}

async function start() {
  const catalog = await get("/days");
  calendar = catalog.days;
  try {
    const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    if (Array.isArray(stored)) {
      customDays = stored.filter((day) => typeof day?.id === "string" && day.id.startsWith("custom-")
        && typeof day.name === "string" && calendar.some(({ day: id }) => id === day.day));
    }
  } catch {
    customDays = [];
  }
  for (const control of [dayType, weatherFilter, byId("save-day"), byId("add-day")]) control.disabled = false;
  for (const filter of [dayType, weatherFilter]) {
    filter.addEventListener("change", () => { filterDays(); update(); });
  }
  selectorA.addEventListener("change", update);
  filterDays(catalog.examples[0].day);
  byId("add-day").addEventListener("click", () => {
    const used = new Set([selectorA.value, ...comparisonSelectors().map((select) => select.value)]);
    const next = [...catalog.examples, ...calendar, ...customDays].find((day) => !used.has(String(day.id ?? day.day)));
    const select = addComparisonDay(String(next?.id ?? next?.day ?? selectorA.value));
    select.focus();
    update();
  });
  byId("save-day").addEventListener("click", saveCustomDay);
  for (const example of catalog.examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = example.label;
    button.addEventListener("click", () => {
      dayType.value = weatherFilter.value = "any";
      filterDays(example.day);
      update();
    });
    byId("examples").append(button);
  }
  await update();
}

byId("controls").addEventListener("submit", (event) => event.preventDefault());
hourInput.addEventListener("input", renderHour);
chart.addEventListener("pointermove", showTooltip);
chart.addEventListener("pointerleave", hideHover);
chart.addEventListener("click", (event) => {
  if (!plot) return;
  const x = event.clientX - chart.getBoundingClientRect().left;
  hourInput.value = hourAt(x);
  renderHour();
});
new ResizeObserver(() => {
  hideHover();
  drawChart();
}).observe(chart);
start().catch(() => { byId("status").textContent = "Сервис пока недоступен. Обновите страницу через минуту."; });
