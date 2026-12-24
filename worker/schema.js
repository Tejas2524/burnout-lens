// Input schema for the burnout assessment form and API validation.
// Categorical options for gender / job_role / company_size / work_mode come
// from the exported model itself (see /api/schema).

export const GROUPS = [
  { id: "profile", title: "About you", description: "Role and experience context." },
  { id: "workload", title: "Workload", description: "Hours, overtime and meeting load." },
  { id: "support", title: "Satisfaction & support", description: "How supported you feel at work." },
  { id: "habits", title: "Sleep & habits", description: "Rest, activity, screen time and caffeine." },
  { id: "mind", title: "Wellbeing check-in", description: "Recent stress, anxiety and low mood." },
];

export const FIELDS = [
  // Profile
  { name: "age", label: "Age", group: "profile", type: "number", min: 18, max: 70, step: 1, default: 32, unit: "years" },
  { name: "gender", label: "Gender", group: "profile", type: "select", fromModel: true, default: "Male" },
  { name: "job_role", label: "Job role", group: "profile", type: "select", fromModel: true, default: "Software Engineer" },
  { name: "experience_years", label: "Years of experience", group: "profile", type: "number", min: 0, max: 40, step: 0.5, default: 5, unit: "years" },
  { name: "company_size", label: "Company size", group: "profile", type: "select", fromModel: true, default: "Mid-size" },
  { name: "work_mode", label: "Work mode", group: "profile", type: "select", fromModel: true, default: "Hybrid" },

  // Workload
  { name: "work_hours_per_week", label: "Hours worked per week", group: "workload", type: "number", min: 20, max: 90, step: 1, default: 47, unit: "h" },
  { name: "overtime_hours", label: "Overtime per week", group: "workload", type: "number", min: 0, max: 40, step: 0.5, default: 6, unit: "h" },
  { name: "meetings_per_day", label: "Meetings per day", group: "workload", type: "number", min: 0, max: 15, step: 0.5, default: 4 },
  { name: "deadlines_missed", label: "Deadlines missed (last quarter)", group: "workload", type: "number", min: 0, max: 20, step: 1, default: 1 },

  // Support
  { name: "job_satisfaction", label: "Job satisfaction", group: "support", type: "number", min: 1, max: 10, step: 0.1, default: 5.5, hint: "1 = very dissatisfied, 10 = very satisfied" },
  { name: "manager_support", label: "Manager support", group: "support", type: "number", min: 1, max: 10, step: 0.1, default: 5.5, hint: "1 = none, 10 = excellent" },
  { name: "work_life_balance", label: "Work-life balance", group: "support", type: "number", min: 1, max: 10, step: 0.1, default: 5, hint: "1 = poor, 10 = excellent" },
  { name: "social_support_score", label: "Social support", group: "support", type: "number", min: 1, max: 10, step: 0.1, default: 5.5, hint: "Support from friends and family" },
  { name: "has_therapy", label: "Currently in therapy / counselling", group: "support", type: "select", options: [{ value: "0", label: "No" }, { value: "1", label: "Yes" }], default: "0" },

  // Habits
  { name: "sleep_hours", label: "Sleep per night", group: "habits", type: "number", min: 3, max: 12, step: 0.1, default: 6.5, unit: "h" },
  { name: "physical_activity_days", label: "Active days per week", group: "habits", type: "number", min: 0, max: 7, step: 1, default: 2.5 },
  { name: "screen_time_hours", label: "Recreational screen time per day", group: "habits", type: "number", min: 0, max: 16, step: 0.1, default: 8, unit: "h" },
  { name: "caffeine_intake", label: "Caffeinated drinks per day", group: "habits", type: "number", min: 0, max: 12, step: 1, default: 2 },

  // Mind
  { name: "stress_level", label: "Stress level", group: "mind", type: "number", min: 1, max: 10, step: 0.1, default: 5.8, hint: "1 = calm, 10 = overwhelmed" },
  { name: "anxiety_score", label: "Anxiety level", group: "mind", type: "number", min: 1, max: 10, step: 0.1, default: 4.5, hint: "1 = none, 10 = severe" },
  { name: "depression_score", label: "Low mood level", group: "mind", type: "number", min: 1, max: 10, step: 0.1, default: 3.1, hint: "1 = none, 10 = severe" },
];
