/* Student Outcome Predictor – frontend logic (vanilla JS) */

/* ------------------------------------------------------------------
 * 1. CONFIGURATION – dropdown options (label shown -> code submitted)
 *    Based on the UCI "Predict Students' Dropout and Academic Success"
 *    documentation. The API determines which codes each field accepts.
 * ------------------------------------------------------------------ */
const yesNo = [{ value: 1, label: "Yes" }, { value: 0, label: "No" }];

const CATEGORY_OPTIONS = {
  yesNo,
  maritalStatus: [
    [1, "Single"], [2, "Married"], [3, "Widower"], [4, "Divorced"], [5, "Facto union"], [6, "Legally separated"],
  ],
  gender: [[0, "Female"], [1, "Male"]],
  attendance: [[1, "Daytime"], [0, "Evening"]],
  nationality: [
    [1, "Portuguese"], [2, "German"], [6, "Spanish"], [11, "Italian"], [13, "Dutch"], [14, "English"],
    [17, "Lithuanian"], [21, "Angolan"], [22, "Cape Verdean"], [24, "Guinean"], [25, "Mozambican"],
    [26, "Santomean"], [32, "Turkish"], [41, "Brazilian"], [62, "Romanian"], [100, "Moldova (Republic of)"],
    [101, "Mexican"], [103, "Ukrainian"], [105, "Russian"], [108, "Cuban"], [109, "Colombian"],
  ],
  applicationMode: [
    [1, "1st phase - general contingent"], [2, "Ordinance No. 612/93"],
    [5, "1st phase - special contingent (Azores Island)"], [7, "Holders of other higher courses"],
    [10, "Ordinance No. 854-B/99"], [15, "International student (bachelor)"],
    [16, "1st phase - special contingent (Madeira Island)"], [17, "2nd phase - general contingent"],
    [18, "3rd phase - general contingent"], [26, "Ordinance No. 533-A/99, item b2) (Different Plan)"],
    [27, "Ordinance No. 533-A/99, item b3 (Other Institution)"], [39, "Over 23 years old"],
    [42, "Transfer"], [43, "Change of course"], [44, "Technological specialization diploma holders"],
    [51, "Change of institution/course"], [53, "Short cycle diploma holders"],
    [57, "Change of institution/course (International)"],
  ],
  course: [
    [33, "Biofuel Production Technologies"], [171, "Animation and Multimedia Design"],
    [8014, "Social Service (evening attendance)"], [9003, "Agronomy"], [9070, "Communication Design"],
    [9085, "Veterinary Nursing"], [9119, "Informatics Engineering"], [9130, "Equinculture"],
    [9147, "Management"], [9238, "Social Service"], [9254, "Tourism"], [9500, "Nursing"],
    [9556, "Oral Hygiene"], [9670, "Advertising and Marketing Management"],
    [9773, "Journalism and Communication"], [9853, "Basic Education"],
    [9991, "Management (evening attendance)"],
  ],
  previousQualification: [
    [1, "Secondary education"], [2, "Higher education - bachelor's degree"], [3, "Higher education - degree"],
    [4, "Higher education - master's"], [5, "Higher education - doctorate"], [6, "Frequency of higher education"],
    [9, "12th year of schooling - not completed"], [10, "11th year of schooling - not completed"],
    [12, "Other - 11th year of schooling"], [14, "10th year of schooling"],
    [15, "10th year of schooling - not completed"],
    [19, "Basic education 3rd cycle (9th/10th/11th year) or equivalent"],
    [38, "Basic education 2nd cycle (6th/7th/8th year) or equivalent"],
    [39, "Technological specialization course"], [40, "Higher education - degree (1st cycle)"],
    [42, "Professional higher technical course"], [43, "Higher education - master (2nd cycle)"],
  ],
  parentQualification: [
    [1, "Secondary Education - 12th year of schooling or eq."], [2, "Higher Education - bachelor's degree"],
    [3, "Higher Education - degree"], [4, "Higher Education - master's"], [5, "Higher Education - doctorate"],
    [6, "Frequency of Higher Education"], [9, "12th year of schooling - not completed"],
    [10, "11th year of schooling - not completed"], [11, "7th year (old)"], [12, "Other - 11th year of schooling"],
    [13, "2nd year complementary high school course"], [14, "10th year of schooling"],
    [18, "General commerce course"], [19, "Basic education 3rd cycle (9th/10th/11th year) or equiv."],
    [20, "Complementary high school course"], [22, "Technical-professional course"],
    [25, "Complementary high school course - not concluded"], [26, "7th year of schooling"],
    [27, "2nd cycle of the general high school course"], [29, "9th year of schooling - not completed"],
    [30, "8th year of schooling"], [31, "General course of administration and commerce"],
    [33, "Supplementary accounting and administration"], [34, "Unknown"], [35, "Can't read or write"],
    [36, "Can read without having a 4th year of schooling"], [37, "Basic education 1st cycle (4th/5th year) or equiv."],
    [38, "Basic education 2nd cycle (6th/7th/8th year) or equiv."], [39, "Technological specialization course"],
    [40, "Higher education - degree (1st cycle)"], [41, "Specialized higher studies course"],
    [42, "Professional higher technical course"], [43, "Higher education - master (2nd cycle)"],
    [44, "Higher education - doctorate (3rd cycle)"],
  ],
  parentOccupation: [
    [0, "Student"],
    [1, "Representatives of the legislative power and executive bodies, directors and executive managers"],
    [2, "Specialists in intellectual and scientific activities"],
    [3, "Intermediate level technicians and professions"], [4, "Administrative staff"],
    [5, "Personal services, security and safety workers and sellers"],
    [6, "Farmers and skilled workers in agriculture, fisheries and forestry"],
    [7, "Skilled workers in industry, construction and craftsmen"],
    [8, "Installation and machine operators and assembly workers"], [9, "Unskilled workers"],
    [10, "Armed forces professions"], [90, "Other situation"], [99, "(blank)"],
    [101, "Armed forces officers"], [102, "Armed forces sergeants"], [103, "Other armed forces personnel"],
    [112, "Directors of administrative and commercial services"],
    [114, "Hotel, catering, trade and other services directors"],
    [121, "Specialists in physical sciences, mathematics, engineering and related techniques"],
    [122, "Health professionals"], [123, "Teachers"],
    [124, "Specialists in finance, accounting, administrative organization, public and commercial relations"],
    [125, "Information and communication technologies specialists"],
    [131, "Intermediate level science and engineering technicians and professions"],
    [132, "Technicians and professionals of intermediate level of health"],
    [134, "Intermediate level technicians from legal, social, sports, cultural and similar services"],
    [135, "Information and communication technology technicians"],
    [141, "Office workers, secretaries in general and data processing operators"],
    [143, "Data, accounting, statistical, financial services and registry-related operators"],
    [144, "Other administrative support staff"], [151, "Personal service workers"], [152, "Sellers"],
    [153, "Personal care workers and the like"], [154, "Protection and security services personnel"],
    [161, "Market-oriented farmers and skilled agricultural and animal production workers"],
    [163, "Farmers, livestock keepers, fishermen, hunters and gatherers, subsistence"],
    [171, "Skilled construction workers and the like, except electricians"],
    [172, "Skilled workers in metallurgy, metalworking and similar"],
    [174, "Skilled workers in electricity and electronics"],
    [175, "Workers in food processing, woodworking, clothing and other industries and crafts"],
    [181, "Fixed plant and machine operators"], [182, "Assembly workers"],
    [183, "Vehicle drivers and mobile equipment operators"],
    [192, "Unskilled workers in agriculture, animal production, fisheries and forestry"],
    [193, "Unskilled workers in extractive industry, construction, manufacturing and transport"],
    [194, "Meal preparation assistants"], [195, "Street vendors (except food) and street service providers"],
  ],
};

/* ------------------------------------------------------------------
 * 2. FORM DEFINITION – exactly the 28 StudentRecord fields
 *    type: "select" (options key) | "number" (min, max, step)
 * ------------------------------------------------------------------ */
const select = (name, label, options) => ({ name, label, type: "select", options });
const number = (name, label, min, max, step = 1, help = "", placeholder = "") => ({
  name, label, type: "number", min, max, step, help, placeholder,
});

const FORM_SECTIONS = [
  { title: "A. Personal information", fields: [
    select("marital_status", "Marital status", "maritalStatus"),
    select("nationality", "Nationality", "nationality"),
    select("gender", "Gender", "gender"),
    number("age_at_enrollment", "Age at enrollment (years)", 15, 100, 1, "Enter the student's age in whole years.", "e.g. 19"),
    select("international", "International student", "yesNo"),
  ]},
  { title: "B. Admission information", fields: [
    select("application_mode", "Application mode", "applicationMode"),
    number("application_order", "Application preference order", 0, 20, 1, "0 means first choice; larger numbers mean a lower preference.", "e.g. 0"),
    select("course", "Course", "course"),
    select("previous_qualification", "Previous qualification", "previousQualification"),
    number("previous_qualification_grade", "Previous qualification grade (0–200)", 0, 200, 0.1, "Use the 0–200 Portuguese grade scale—not a percentage.", "e.g. 145.0"),
    number("admission_grade", "Admission grade (0–200)", 0, 200, 0.1, "Use the 0–200 Portuguese admission scale—not a percentage.", "e.g. 130.5"),
  ]},
  { title: "C. Family and background", fields: [
    select("mothers_qualification", "Mother's qualification", "parentQualification"),
    select("fathers_qualification", "Father's qualification", "parentQualification"),
    select("mothers_occupation", "Mother's occupation", "parentOccupation"),
    select("fathers_occupation", "Father's occupation", "parentOccupation"),
    select("displaced", "Displaced", "yesNo"),
    select("educational_special_needs", "Educational special needs", "yesNo"),
  ]},
  { title: "D. Enrollment information", fields: [
    select("daytime_evening_attendance", "Daytime/evening attendance", "attendance"),
    select("scholarship_holder", "Scholarship holder", "yesNo"),
  ]},
  { title: "E. First-semester academic performance", fields: [
    number("curricular_units_1st_sem_credited", "Course units credited", 0, 100, 1, "Whole number of first-semester units granted by prior credit.", "e.g. 0"),
    number("curricular_units_1st_sem_enrolled", "Course units enrolled", 0, 100, 1, "Whole number of first-semester units in which the student enrolled.", "e.g. 6"),
    number("curricular_units_1st_sem_evaluations", "Course unit evaluations", 0, 100, 1, "Whole number of first-semester evaluation attempts.", "e.g. 6"),
    number("curricular_units_1st_sem_approved", "Course units passed", 0, 100, 1, "Whole number of first-semester course units the student passed.", "e.g. 5"),
    number("curricular_units_1st_sem_grade", "First-semester average grade (0–20)", 0, 20, 0.01, "Average mark for first-semester course units on the 0–20 scale—not a percentage.", "e.g. 13.50"),
    number("curricular_units_1st_sem_without_evaluations", "Course units without evaluation", 0, 100, 1, "Whole number of enrolled first-semester units with no evaluation.", "e.g. 0"),
  ]},
  { title: "F. Economic indicators", fields: [
    number("unemployment_rate", "Unemployment rate (%)", 0, 100, 0.01, "Enter the percentage number: use 7.5 for 7.5%, not 0.075.", "e.g. 7.5"),
    number("inflation_rate", "Inflation rate (%)", -20, 100, 0.01, "Enter the percentage number; a negative value represents deflation.", "e.g. 2.8"),
    number("gdp", "GDP growth rate (%)", -100, 100, 0.01, "Enter annual GDP growth as a percentage, not a currency amount; negative values mean contraction.", "e.g. 1.7"),
  ]},
];

const ALL_FIELDS = FORM_SECTIONS.flatMap((section) => section.fields);

/* ------------------------------------------------------------------
 * 3. FORM RENDERING
 * ------------------------------------------------------------------ */
const form = document.getElementById("prediction-form");
const alertBanner = document.getElementById("alert-banner");
const loadingEl = document.getElementById("loading");
const resultsEl = document.getElementById("results");
const predictButton = document.getElementById("predict-button");
const resetButton = document.getElementById("reset-button");

function modelOptions(field, config) {
  const codes = config.category_codes?.[field.name] ?? config.fields?.[field.name]?.enum;
  if (!Array.isArray(codes) || !codes.length || !codes.every(Number.isInteger)) {
    throw new Error(`No valid options are available for ${field.label}.`);
  }

  const labels = CATEGORY_OPTIONS[field.options].map((option) => (
    Array.isArray(option) ? { value: option[0], label: option[1] } : option
  ));
  const allowed = new Set(codes);
  const options = labels.filter(({ value }) => allowed.delete(value));
  for (const value of allowed) {
    options.push({ value, label: `Code ${value}` });
  }
  return options;
}

function buildField(field, options) {
  const wrapper = document.createElement("div");
  wrapper.className = "field";
  wrapper.dataset.field = field.name;

  const label = document.createElement("label");
  label.htmlFor = field.name;
  label.textContent = field.label;

  let control;
  if (field.type === "select") {
    control = document.createElement("select");
    control.add(new Option("Select…", ""));
    options.forEach((o) => control.add(new Option(o.label, String(o.value))));
  } else {
    control = document.createElement("input");
    control.type = "number";
    control.min = field.min;
    control.max = field.max;
    control.step = field.step;
    control.inputMode = "decimal";
    control.placeholder = field.placeholder;
  }
  control.id = field.name;
  control.name = field.name;
  control.required = true;

  const help = document.createElement("div");
  help.className = "field-help";
  help.id = `${field.name}-help`;
  if (field.type === "number") {
    const numberType = field.step === 1 ? "Whole number" : "Number";
    help.textContent = `${field.help} ${numberType} from ${field.min} to ${field.max}.`;
  }

  control.setAttribute(
    "aria-describedby",
    field.type === "number" ? `${field.name}-help ${field.name}-error` : `${field.name}-error`,
  );

  const error = document.createElement("div");
  error.className = "field-error";
  error.id = `${field.name}-error`;

  control.addEventListener("blur", () => validateField(field));
  control.addEventListener("input", () => clearFieldError(field));

  wrapper.append(label, control);
  if (field.type === "number") wrapper.append(help);
  wrapper.append(error);
  return wrapper;
}

function renderForm(config) {
  const container = document.getElementById("form-sections");
  const options = new Map(ALL_FIELDS.filter((field) => field.type === "select")
    .map((field) => [field.name, modelOptions(field, config)]));
  FORM_SECTIONS.forEach((section) => {
    const card = document.createElement("section");
    card.className = "card";
    const heading = document.createElement("h2");
    heading.textContent = section.title;
    const grid = document.createElement("div");
    grid.className = "field-grid";
    section.fields.forEach((field) => grid.appendChild(buildField(field, options.get(field.name))));
    card.append(heading, grid);
    container.appendChild(card);
  });
}

/* ------------------------------------------------------------------
 * 4. VALIDATION (mirrors Pydantic constraints; backend is authoritative)
 * ------------------------------------------------------------------ */
function setFieldError(field, message) {
  const wrapper = form.querySelector(`[data-field="${field.name}"]`);
  wrapper.classList.add("invalid");
  wrapper.querySelector(".field-error").textContent = message;
  document.getElementById(field.name).setAttribute("aria-invalid", "true");
}

function clearFieldError(field) {
  const wrapper = form.querySelector(`[data-field="${field.name}"]`);
  wrapper.classList.remove("invalid");
  wrapper.querySelector(".field-error").textContent = "";
  document.getElementById(field.name).removeAttribute("aria-invalid");
}

/** Returns true if the field is valid; otherwise shows an error and returns false. */
function validateField(field) {
  const control = document.getElementById(field.name);
  const raw = control.value.trim();
  clearFieldError(field);

  if (raw === "") {
    setFieldError(field, field.type === "select" ? "Please select an option." : "This field is required.");
    return false;
  }
  if (field.type === "number") {
    const value = Number(raw);
    if (!Number.isFinite(value)) { setFieldError(field, "Enter a valid number."); return false; }
    if (value < field.min || value > field.max) {
      setFieldError(field, `Must be between ${field.min} and ${field.max}.`);
      return false;
    }
    if (field.step === 1 && !Number.isInteger(value)) { setFieldError(field, "Enter a whole number."); return false; }
  }
  return true;
}

function validateAllFields() {
  // Validate every field (no short-circuit) so all errors are shown at once.
  const results = ALL_FIELDS.map(validateField);
  const firstInvalid = ALL_FIELDS.find((_, i) => !results[i]);
  if (firstInvalid) document.getElementById(firstInvalid.name).focus();
  return results.every(Boolean);
}

/* ------------------------------------------------------------------
 * 5. PAYLOAD + API
 * ------------------------------------------------------------------ */
function buildPayload() {
  const payload = {};
  ALL_FIELDS.forEach((field) => {
    payload[field.name] = Number(document.getElementById(field.name).value);
  });
  return payload; // exactly the 28 fields, all numeric
}

function showBanner(title, messages = []) {
  alertBanner.replaceChildren();
  const strong = document.createElement("strong");
  strong.textContent = title;
  alertBanner.appendChild(strong);
  if (messages.length) {
    const list = document.createElement("ul");
    messages.forEach((m) => { const li = document.createElement("li"); li.textContent = m; list.appendChild(li); });
    alertBanner.appendChild(list);
  }
  alertBanner.hidden = false;
  alertBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function hideBanner() { alertBanner.hidden = true; }

/** Pull a readable message out of FastAPI's `detail`, which this API returns as
 *  a string, a Pydantic list of {loc, msg}, or an object {message, reason | issues}. */
function describeDetail(detail) {
  if (typeof detail === "string") return [detail];
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    return [detail.message, detail.reason].filter(Boolean);
  }
  return [];
}

/** Turn a 422 body into readable messages and mark the offending fields. */
function handleValidationError(body) {
  const detail = body?.detail;
  // Pydantic schema errors: detail is a list. Service validation errors: detail.issues.
  const items = Array.isArray(detail) ? detail : Array.isArray(detail?.issues) ? detail.issues : [];
  const messages = [];

  items.forEach((item) => {
    if (typeof item === "string") { messages.push(item); return; }
    const fieldName = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : (item.field ?? item.column ?? item.name);
    const field = ALL_FIELDS.find((f) => f.name === fieldName);
    const text = item.msg ?? item.message ?? item.issue ?? JSON.stringify(item);
    if (field) setFieldError(field, text);
    messages.push(field ? `${field.label}: ${text}` : text);
  });

  const title = detail?.message || "The server rejected some of the values.";
  showBanner(title, messages.length ? messages : ["Please check your inputs."]);
}

async function requestPrediction(payload) {
  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let body = null;
  try { body = await response.json(); } catch { /* non-JSON error body */ }
  return { response, body };
}

/* ------------------------------------------------------------------
 * 6. RESULT NORMALISATION + DISPLAY
 *    The exact /predict response shape was not inspected, so this accepts
 *    common shapes. Adjust here if your response differs.
 * ------------------------------------------------------------------ */
const CLASSES = {
  dropout: "Dropout",
  enrolled: "Enrolled",
  graduate: "Graduate",
};

function classKeyFromLabel(label) {
  const text = String(label).toLowerCase();
  if (text.includes("drop")) return "dropout";
  if (text.includes("enrol")) return "enrolled";
  if (text.includes("grad")) return "graduate";
  return null;
}

function normalizePrediction(data) {
  const label = data.prediction ?? data.predicted_outcome ?? data.predicted_class ?? data.outcome ?? data.label;
  const probabilities = { dropout: null, enrolled: null, graduate: null };

  const nested = data.probabilities ?? data.class_probabilities ?? data.probability;
  if (nested && typeof nested === "object" && !Array.isArray(nested)) {
    Object.entries(nested).forEach(([key, value]) => {
      const classKey = classKeyFromLabel(key);
      if (classKey) probabilities[classKey] = Number(value);
    });
  }
  // Flat keys such as dropout_probability
  Object.keys(CLASSES).forEach((key) => {
    const flat = data[`${key}_probability`] ?? data[`prob_${key}`] ?? data[`${key}_prob`];
    if (probabilities[key] === null && flat !== undefined) probabilities[key] = Number(flat);
  });

  const values = Object.values(probabilities);
  if (!label || values.some((v) => v === null || Number.isNaN(v))) {
    console.error("Unexpected /predict response:", data);
    throw new Error("The API response was not in the expected format.");
  }
  // Accept probabilities given as 0–1 or 0–100.
  const scale = Math.max(...values) > 1 ? 1 : 100;
  Object.keys(probabilities).forEach((k) => { probabilities[k] *= scale; });

  return { label: String(label), classKey: classKeyFromLabel(label), probabilities };
}

function displayResult({ label, classKey, probabilities }) {
  const badge = document.getElementById("outcome-badge");
  badge.className = `outcome-badge ${classKey || "unknown"}`;
  badge.textContent = `Predicted outcome: ${label}`;

  const list = document.getElementById("probability-list");
  list.replaceChildren();
  Object.entries(CLASSES).forEach(([key, name]) => {
    const percent = probabilities[key];
    const row = document.createElement("div");
    row.className = "probability-row";
    row.innerHTML = `
      <div class="probability-label"><span>${name} probability</span><span>${percent.toFixed(1)}%</span></div>
      <div class="bar-track" role="progressbar" aria-valuemin="0" aria-valuemax="100"
           aria-valuenow="${percent.toFixed(1)}" aria-label="${name} probability">
        <div class="bar-fill ${key}" style="width:${Math.min(percent, 100)}%"></div>
      </div>`;
    list.appendChild(row);
  });
  resultsEl.hidden = false;
  resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ------------------------------------------------------------------
 * 7. EVENT HANDLERS
 * ------------------------------------------------------------------ */
function setLoading(isLoading) {
  loadingEl.hidden = !isLoading;
  predictButton.disabled = isLoading;
}

async function handleSubmit(event) {
  event.preventDefault();
  hideBanner();
  resultsEl.hidden = true;

  if (!validateAllFields()) {
    showBanner("Please fix the highlighted fields before predicting.");
    return;
  }

  setLoading(true);
  try {
    const { response, body } = await requestPrediction(buildPayload());
    if (response.status === 422) return handleValidationError(body);
    if (response.status === 503) return showBanner("The model is not available right now (503).", describeDetail(body?.detail));
    if (!response.ok) return showBanner(`Request failed (${response.status}).`, describeDetail(body?.detail));
    displayResult(normalizePrediction(body));
  } catch (error) {
    const isNetwork = error instanceof TypeError;
    showBanner(isNetwork ? "Could not reach the server." : "Could not display the prediction.", [error.message]);
  } finally {
    setLoading(false);
  }
}

function resetForm() {
  form.reset();
  ALL_FIELDS.forEach(clearFieldError);
  hideBanner();
  resultsEl.hidden = true;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function initializeForm() {
  try {
    const response = await fetch("/app/config", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(response.status === 503 ? "The prediction model is unavailable." : `Request failed (${response.status}).`);
    }
    renderForm(await response.json());
    predictButton.disabled = false;
    resetButton.disabled = false;
    form.addEventListener("submit", handleSubmit);
    resetButton.addEventListener("click", resetForm);
  } catch (error) {
    showBanner("Could not load the prediction form.", [error.message]);
  }
}

initializeForm();
document.getElementById("results-reset-button").addEventListener("click", resetForm);
// "Another prediction" keeps the values so the user can tweak a few inputs.
document.getElementById("another-button").addEventListener("click", () => {
  resultsEl.hidden = true;
  window.scrollTo({ top: 0, behavior: "smooth" });
});
