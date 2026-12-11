const byId = (id) => document.getElementById(id);
const selectorA = byId("day-a");
const selectorB = byId("day-b");
const dayType = byId("day-type");
const weatherFilter = byId("day-weather");
const compare = byId("compare");
const hourInput = byId("hour");
const chart = byId("chart");
const guide = byId("chart-guide");
const tooltip = byId("chart-tooltip");
const context = chart.getContext("2d");
const colors = ["#17684d", "#365ab2"];
const format = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 });
const cache = new Map();
let forecasts = [];
let activeRequest;
let plot;
let calendar = [];

const time = (hour) => `${String(hour).padStart(2, "0")}:00`;
const dayName = (day) => `День ${day.day} · ${day.weekday.toLowerCase()}`;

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
      row.append(forecasts.length === 1 ? "Аренд за час" : `День ${day.day} · аренд`, value);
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
  const cards = forecasts.map((day) => {
    const card = byId("summary-template").content.firstElementChild.cloneNode(true);
    const total = day.hours.reduce((sum, hour) => sum + hour.predicted_rentals, 0);
    const peak = day.hours.reduce((best, hour) => hour.predicted_rentals > best.predicted_rentals ? hour : best);
    card.querySelector("h3").textContent = dayName(day);
    card.querySelector(".daily").textContent = integer.format(total);
    card.querySelector(".peak").textContent = day.open_hours ? `${time(peak.hour)} · ${integer.format(peak.predicted_rentals)}` : "Закрыто";
    const weather = `${format.format(day.temperature_c)} °C в среднем · ${format.format(day.rain_mm)} мм осадков`;
    card.querySelector(".weather").textContent = `${weather} · ${day.open_hours} ч работы${day.holiday ? " · праздник" : ""}`;
    return card;
  });
  byId("summaries").replaceChildren(...cards);
  byId("legend").replaceChildren(...forecasts.map((day) => {
    const label = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = "swatch";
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
  context.fillStyle = "#4a5e54";
  context.strokeStyle = "#d7ded1";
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
    context.strokeStyle = colors[index];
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
    context.fillStyle = colors[index];
    context.strokeStyle = "#fcfdf9";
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
    result.textContent = `День ${day.day} · ${integer.format(hour.predicted_rentals)} аренд`;
    line.append(result, `${hour.open ? "Прокат открыт" : "Прокат закрыт"} · ${format.format(hour.temperature_c)} °C · ${format.format(hour.rain_mm)} мм осадков`);
    return line;
  }));
  drawChart();
}

function renderTable() {
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const label of ["Час", ...forecasts.map((day) => `День ${day.day}, аренд`)]) {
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
  byId("second-day").hidden = !compare.checked;
  if (!selectorA.value) {
    resetChart("Для этих условий дней нет. Измените фильтры.");
    return;
  }
  const controller = new AbortController();
  activeRequest = controller;
  const selected = [selectorA.value];
  if (compare.checked && selectorB.value !== selectorA.value) selected.push(selectorB.value);
  byId("status").textContent = "Загружаем прогноз…";
  try {
    const results = await Promise.all(selected.map((day) => getForecast(day, controller.signal)));
    if (controller.signal.aborted) return;
    forecasts = results;
    hideHover();
    renderSummaries();
    byId("chart-content").hidden = false;
    byId("data-panel").hidden = false;
    byId("status").textContent = compare.checked && selected.length === 1 ? "Для сравнения выберите другой день." : "";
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
  selectorB.append(...calendar.map((day) => new Option(dayName(day), day.day)));
  for (const selector of [selectorB, dayType, weatherFilter]) {
    selector.disabled = false;
  }
  for (const filter of [dayType, weatherFilter]) {
    filter.addEventListener("change", () => { filterDays(); update(); });
  }
  for (const selector of [selectorA, selectorB]) selector.addEventListener("change", update);
  filterDays(catalog.examples[0].day);
  selectorB.value = catalog.examples[1].day;
  compare.disabled = false;
  compare.addEventListener("change", update);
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
