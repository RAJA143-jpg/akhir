 (cd "$(git rev-parse --show-toplevel)" && git apply --3way <<'EOF' 
diff --git a/app.py b/app.py
new file mode 100644
index 0000000000000000000000000000000000000000..be8d0b6b57145410a859398c186a27c505a240dd
--- /dev/null
+++ b/app.py
@@ -0,0 +1,508 @@
+import json
+import os
+import re
+from copy import deepcopy
+from typing import Any, Dict, List
+
+from dotenv import load_dotenv
+from flask import Flask, render_template_string, request
+from openai import OpenAI
+
+load_dotenv()
+
+app = Flask(__name__)
+
+MODEL_NAME = "gpt-4o-mini"
+TEMPERATURE = 0.7
+MAX_RETRIES = 2
+REQUEST_TIMEOUT_SECONDS = 25
+
+
+def fallback_response(profile: Dict[str, str]) -> Dict[str, Any]:
+    stream = (profile.get("stream") or "your stream").strip() or "your stream"
+    skills_text = (profile.get("skills") or "communication, problem solving").strip()
+    skills = [s.strip() for s in skills_text.split(",") if s.strip()] or [
+        "Communication",
+        "Problem solving",
+    ]
+
+    return {
+        "career_matches": [
+            {
+                "title": "Data Analyst",
+                "match_score": 78,
+                "why": f"Good for analytical learners from {stream} with interest in practical problem solving.",
+                "skills_needed": ["Excel", "SQL", "Python", "Data Visualization"],
+                "salary_growth": {
+                    "1_year": "Entry-level stipend or fresher salary in analytics roles",
+                    "3_year": "Steady growth after project experience and dashboard ownership",
+                    "5_year": "Strong growth with domain specialization and leadership skills",
+                },
+                "competition": "Medium",
+                "difficulty": "Moderate",
+            },
+            {
+                "title": "Digital Marketing Specialist",
+                "match_score": 74,
+                "why": f"Fits profiles with creative thinking, communication, and strengths like {', '.join(skills[:2])}.",
+                "skills_needed": ["SEO", "Content Strategy", "Ads Platforms", "Analytics Basics"],
+                "salary_growth": {
+                    "1_year": "Begin with internship or junior marketing role",
+                    "3_year": "Growth through campaign performance and certifications",
+                    "5_year": "Higher roles in growth marketing or brand strategy",
+                },
+                "competition": "High",
+                "difficulty": "Easy",
+            },
+        ],
+        "roadmap": [
+            {"step": 1, "action": "Identify one target career and one backup career", "timeline": "1-2 weeks"},
+            {"step": 2, "action": "Complete one beginner course and build one project", "timeline": "1-2 months"},
+            {"step": 3, "action": "Apply for internships/jobs and improve interview skills", "timeline": "2-4 months"},
+        ],
+        "backup_options": ["Operations Executive", "Customer Success Associate"],
+        "side_options": ["Freelance content writing", "Part-time tutoring"],
+        "summary": "Start with a practical, skill-first approach. Build projects, stay consistent, and keep one backup path active.",
+    }
+
+
+def parse_json_safely(raw_text: str) -> Dict[str, Any] | None:
+    if not raw_text:
+        return None
+
+    candidates: List[str] = []
+    cleaned = raw_text.strip()
+    candidates.append(cleaned)
+
+    code_blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
+    candidates.extend(code_blocks)
+
+    first_brace = cleaned.find("{")
+    last_brace = cleaned.rfind("}")
+    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
+        candidates.append(cleaned[first_brace : last_brace + 1])
+
+    for item in candidates:
+        try:
+            parsed = json.loads(item)
+            if isinstance(parsed, dict):
+                return parsed
+        except json.JSONDecodeError:
+            continue
+
+    return None
+
+
+def coerce_output_shape(data: Dict[str, Any], profile: Dict[str, str]) -> Dict[str, Any]:
+    result = deepcopy(fallback_response(profile))
+    if not isinstance(data, dict):
+        return result
+
+    career_matches = data.get("career_matches")
+    if isinstance(career_matches, list) and career_matches:
+        normalized_matches = []
+        for item in career_matches[:6]:
+            if not isinstance(item, dict):
+                continue
+            salary_growth = item.get("salary_growth") if isinstance(item.get("salary_growth"), dict) else {}
+            normalized_matches.append(
+                {
+                    "title": str(item.get("title") or "Career Option"),
+                    "match_score": int(float(item.get("match_score") or 0)) if str(item.get("match_score", "")).strip() else 0,
+                    "why": str(item.get("why") or "Potential fit based on your profile."),
+                    "skills_needed": item.get("skills_needed") if isinstance(item.get("skills_needed"), list) else [],
+                    "salary_growth": {
+                        "1_year": str(salary_growth.get("1_year") or "Not specified"),
+                        "3_year": str(salary_growth.get("3_year") or "Not specified"),
+                        "5_year": str(salary_growth.get("5_year") or "Not specified"),
+                    },
+                    "competition": str(item.get("competition") or "Medium"),
+                    "difficulty": str(item.get("difficulty") or "Moderate"),
+                }
+            )
+        if normalized_matches:
+            result["career_matches"] = normalized_matches
+
+    roadmap = data.get("roadmap")
+    if isinstance(roadmap, list) and roadmap:
+        normalized_roadmap = []
+        for step in roadmap[:10]:
+            if not isinstance(step, dict):
+                continue
+            step_num_raw = step.get("step")
+            try:
+                step_num = int(float(step_num_raw))
+            except (TypeError, ValueError):
+                step_num = len(normalized_roadmap) + 1
+            normalized_roadmap.append(
+                {
+                    "step": step_num,
+                    "action": str(step.get("action") or "Action not specified"),
+                    "timeline": str(step.get("timeline") or "Flexible"),
+                }
+            )
+        if normalized_roadmap:
+            result["roadmap"] = normalized_roadmap
+
+    for list_key in ["backup_options", "side_options"]:
+        value = data.get(list_key)
+        if isinstance(value, list) and value:
+            result[list_key] = [str(v) for v in value if str(v).strip()]
+
+    summary = data.get("summary")
+    if isinstance(summary, str) and summary.strip():
+        result["summary"] = summary.strip()
+
+    return result
+
+
+def build_prompt(profile: Dict[str, str]) -> str:
+    return (
+        "You are a practical career advisor for Indian students.\n\n"
+        "Return ONLY valid JSON.\n"
+        "No explanations.\n"
+        "No markdown.\n"
+        "No extra text.\n\n"
+        "Strictly follow this JSON schema:\n"
+        "{\n"
+        '  "career_matches": [\n'
+        "    {\n"
+        '      "title": "string",\n'
+        '      "match_score": number,\n'
+        '      "why": "string",\n'
+        '      "skills_needed": ["string"],\n'
+        '      "salary_growth": {"1_year":"string","3_year":"string","5_year":"string"},\n'
+        '      "competition": "Low/Medium/High",\n'
+        '      "difficulty": "Easy/Moderate/Hard"\n'
+        "    }\n"
+        "  ],\n"
+        '  "roadmap": [{"step": number, "action":"string", "timeline":"string"}],\n'
+        '  "backup_options": ["string"],\n'
+        '  "side_options": ["string"],\n'
+        '  "summary": "string"\n'
+        "}\n\n"
+        f"User profile: {json.dumps(profile, ensure_ascii=False)}"
+    )
+
+
+def get_ai_career_plan(profile: Dict[str, str], api_key: str | None) -> Dict[str, Any]:
+    if not api_key:
+        return fallback_response(profile)
+
+    prompt = build_prompt(profile)
+
+    try:
+        client = OpenAI(api_key=api_key)
+    except Exception:
+        return fallback_response(profile)
+
+    for _ in range(MAX_RETRIES):
+        try:
+            response = client.with_options(timeout=REQUEST_TIMEOUT_SECONDS).chat.completions.create(
+                model=MODEL_NAME,
+                temperature=TEMPERATURE,
+                messages=[
+                    {"role": "system", "content": "You are a practical career advisor for Indian students."},
+                    {"role": "user", "content": prompt},
+                ],
+            )
+            text = (response.choices[0].message.content or "").strip()
+            parsed = parse_json_safely(text)
+            if parsed:
+                return coerce_output_shape(parsed, profile)
+        except Exception:
+            continue
+
+    return fallback_response(profile)
+
+
+PAGE_TEMPLATE = """
+<!doctype html>
+<html lang="en">
+<head>
+  <meta charset="UTF-8">
+  <meta name="viewport" content="width=device-width, initial-scale=1.0">
+  <title>Career GPS</title>
+  <style>
+    :root {
+      --bg: #0f1117;
+      --card: #1a1d26;
+      --text: #e6e8ee;
+      --muted: #9aa3b2;
+      --accent: #6ea8fe;
+      --accent2: #8b5cf6;
+      --border: #2a3040;
+      --danger: #ff6b6b;
+      --ok: #4ade80;
+    }
+    * { box-sizing: border-box; }
+    body {
+      margin: 0;
+      font-family: Inter, Segoe UI, Arial, sans-serif;
+      background: radial-gradient(circle at top right, #1f2540, var(--bg));
+      color: var(--text);
+      min-height: 100vh;
+      padding: 28px 14px;
+    }
+    .container {
+      max-width: 980px;
+      margin: 0 auto;
+    }
+    .title {
+      text-align: center;
+      margin-bottom: 20px;
+    }
+    .title h1 {
+      margin: 0;
+      font-size: 2rem;
+      letter-spacing: 0.5px;
+      background: linear-gradient(90deg, var(--accent), var(--accent2));
+      -webkit-background-clip: text;
+      -webkit-text-fill-color: transparent;
+    }
+    .panel {
+      background: rgba(26, 29, 38, 0.95);
+      border: 1px solid var(--border);
+      border-radius: 14px;
+      padding: 18px;
+      margin-bottom: 16px;
+      box-shadow: 0 16px 40px rgba(0, 0, 0, 0.25);
+    }
+    .grid {
+      display: grid;
+      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
+      gap: 12px;
+    }
+    label {
+      font-size: 0.88rem;
+      color: var(--muted);
+      margin-bottom: 6px;
+      display: block;
+    }
+    input, select, textarea {
+      width: 100%;
+      background: #111521;
+      border: 1px solid var(--border);
+      color: var(--text);
+      border-radius: 10px;
+      padding: 10px 12px;
+      font-size: 0.95rem;
+      outline: none;
+    }
+    textarea { min-height: 90px; resize: vertical; }
+    .btn {
+      border: none;
+      border-radius: 10px;
+      background: linear-gradient(90deg, var(--accent), var(--accent2));
+      color: white;
+      font-weight: 600;
+      padding: 11px 16px;
+      margin-top: 12px;
+      cursor: pointer;
+      width: 100%;
+    }
+    .alert {
+      border: 1px solid #664400;
+      background: #2a2208;
+      color: #ffd58a;
+      border-radius: 10px;
+      padding: 10px 12px;
+      margin-bottom: 12px;
+      font-size: 0.92rem;
+    }
+    .result-grid {
+      display: grid;
+      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
+      gap: 12px;
+    }
+    .card {
+      border: 1px solid var(--border);
+      border-radius: 12px;
+      padding: 12px;
+      background: #121722;
+    }
+    .card h3 { margin: 2px 0 8px; }
+    .meta { color: var(--muted); font-size: 0.86rem; margin-bottom: 8px; }
+    ul { margin: 8px 0; padding-left: 18px; }
+    .pill {
+      display: inline-block;
+      border: 1px solid var(--border);
+      border-radius: 999px;
+      padding: 4px 9px;
+      font-size: 0.78rem;
+      margin-right: 6px;
+      margin-bottom: 6px;
+      color: var(--muted);
+    }
+    .footer-note {
+      text-align: center;
+      color: var(--muted);
+      font-size: 0.8rem;
+      margin-top: 18px;
+    }
+  </style>
+</head>
+<body>
+  <div class="container">
+    <div class="title">
+      <h1>Career GPS</h1>
+      <p style="color: var(--muted); margin-top: 8px;">AI-powered direction for your next career move.</p>
+    </div>
+
+    {% if api_warning %}
+      <div class="alert">⚠️ OPENAI_API_KEY not found. Showing fallback guidance.</div>
+    {% endif %}
+
+    <div class="panel">
+      <form method="post">
+        <div class="grid">
+          <div>
+            <label>Name</label>
+            <input name="name" value="{{ form_data.name }}" placeholder="Your name">
+          </div>
+          <div>
+            <label>Age</label>
+            <input name="age" value="{{ form_data.age }}" placeholder="e.g., 21">
+          </div>
+          <div>
+            <label>Qualification</label>
+            <input name="qualification" value="{{ form_data.qualification }}" placeholder="e.g., B.Tech">
+          </div>
+          <div>
+            <label>Stream</label>
+            <input name="stream" value="{{ form_data.stream }}" placeholder="e.g., Computer Science">
+          </div>
+          <div>
+            <label>Skills (comma-separated)</label>
+            <input name="skills" value="{{ form_data.skills }}" placeholder="e.g., Python, SQL, Communication">
+          </div>
+          <div>
+            <label>Interests</label>
+            <input name="interests" value="{{ form_data.interests }}" placeholder="e.g., AI, Design, Business">
+          </div>
+          <div>
+            <label>Experience</label>
+            <input name="experience" value="{{ form_data.experience }}" placeholder="e.g., Internship in web development">
+          </div>
+          <div>
+            <label>Risk Level</label>
+            <select name="risk_level">
+              {% for risk in ["Low", "Medium", "High"] %}
+                <option value="{{ risk }}" {% if form_data.risk_level == risk %}selected{% endif %}>{{ risk }}</option>
+              {% endfor %}
+            </select>
+          </div>
+        </div>
+        <button type="submit" class="btn">Generate Career Plan</button>
+      </form>
+    </div>
+
+    {% if result %}
+      <div class="panel">
+        <h2 style="margin-top:0;">Career Recommendations</h2>
+        <div class="result-grid">
+          {% for career in result.career_matches %}
+            <div class="card">
+              <h3>{{ career.title }}</h3>
+              <div class="meta">Match Score: {{ career.match_score }} / 100</div>
+              <p>{{ career.why }}</p>
+              <div>
+                <span class="pill">Competition: {{ career.competition }}</span>
+                <span class="pill">Difficulty: {{ career.difficulty }}</span>
+              </div>
+              <h4>Skills Needed</h4>
+              <ul>
+                {% for skill in career.skills_needed %}
+                  <li>{{ skill }}</li>
+                {% endfor %}
+              </ul>
+              <h4>Salary Growth</h4>
+              <ul>
+                <li>1 Year: {{ career.salary_growth["1_year"] }}</li>
+                <li>3 Years: {{ career.salary_growth["3_year"] }}</li>
+                <li>5 Years: {{ career.salary_growth["5_year"] }}</li>
+              </ul>
+            </div>
+          {% endfor %}
+        </div>
+      </div>
+
+      <div class="panel">
+        <h2 style="margin-top:0;">Step-by-Step Roadmap</h2>
+        <ul>
+          {% for step in result.roadmap %}
+            <li><strong>Step {{ step.step }}:</strong> {{ step.action }} <span style="color: var(--muted)">({{ step.timeline }})</span></li>
+          {% endfor %}
+        </ul>
+      </div>
+
+      <div class="panel">
+        <h2 style="margin-top:0;">Backup & Side Options</h2>
+        <div class="grid">
+          <div>
+            <h4>Backup Options</h4>
+            <ul>
+              {% for item in result.backup_options %}
+                <li>{{ item }}</li>
+              {% endfor %}
+            </ul>
+          </div>
+          <div>
+            <h4>Side Options</h4>
+            <ul>
+              {% for item in result.side_options %}
+                <li>{{ item }}</li>
+              {% endfor %}
+            </ul>
+          </div>
+        </div>
+      </div>
+
+      <div class="panel">
+        <h2 style="margin-top:0;">Summary</h2>
+        <p>{{ result.summary }}</p>
+      </div>
+    {% endif %}
+
+    <p class="footer-note">Run with: <code>python app.py</code> → Open <code>http://127.0.0.1:5000</code></p>
+  </div>
+</body>
+</html>
+"""
+
+
+@app.route("/", methods=["GET", "POST"])
+def index():
+    default_form = {
+        "name": "",
+        "age": "",
+        "qualification": "",
+        "stream": "",
+        "skills": "",
+        "interests": "",
+        "experience": "",
+        "risk_level": "Medium",
+    }
+
+    result = None
+    form_data = dict(default_form)
+
+    api_key = os.getenv("OPENAI_API_KEY")
+    api_warning = not bool(api_key)
+
+    if request.method == "POST":
+        for key in form_data:
+            form_data[key] = (request.form.get(key) or "").strip() if key != "risk_level" else (request.form.get(key) or "Medium")
+
+        result = get_ai_career_plan(form_data, api_key)
+
+    return render_template_string(
+        PAGE_TEMPLATE,
+        result=result,
+        form_data=form_data,
+        api_warning=api_warning,
+    )
+
+
+if __name__ == "__main__":
+    app.run(host="127.0.0.1", port=5000, debug=False)
 
EOF
)
