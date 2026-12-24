"""
Interactive local web prototype for prospective household electricity consumption simulation.

Zero external web-framework dependencies (uses Python stdlib http.server + embedded HTML/SVG/JS).
Run with: python src/app.py
Then open http://127.0.0.1:8050 in your browser.
"""

from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))

from scenario_engine import (  # noqa: E402
    CAMEROON_CLIMATE_PROFILES,
    DEFAULT_APPLIANCE_PRESETS,
    ApplianceEvent,
    ApplianceItem,
    MeterReading,
    ScenarioConfig,
    compare_scenarios,
    load_trained_models,
)

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS = load_trained_models()
METRICS = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))

HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TPE Sujet 10 — Simulateur Prospectif Électrique (Cameroun)</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --primary: #1d4ed8;
      --accent: #0f766e;
      --warn-bg: #fffbeb;
      --warn-border: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.45;
    }
    header {
      background: linear-gradient(120deg, #0f172a, #1e3a8a);
      color: #fff; padding: 18px 28px;
    }
    header h1 { margin: 0 0 4px; font-size: 1.35rem; }
    header p { margin: 0; font-size: 0.9rem; opacity: 0.88; }
    .container { max-width: 1240px; margin: 20px auto; padding: 0 18px 40px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 16px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); margin-bottom: 16px;
    }
    .card h2 { margin: 0 0 12px; font-size: 1.05rem; color: #1e293b; border-bottom: 1px solid var(--border); padding-bottom: 6px; }
    label { display: block; font-size: 0.83rem; font-weight: 600; color: var(--muted); margin: 8px 0 4px; }
    input, select {
      width: 100%; padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px;
      font-size: 0.9rem; background: #fff;
    }
    .row-inline { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 8px; }
    th, td { border: 1px solid var(--border); padding: 6px 8px; text-align: left; }
    th { background: #f1f5f9; font-weight: 600; }
    .btn {
      display: inline-block; padding: 8px 14px; border: none; border-radius: 6px;
      font-weight: 600; font-size: 0.86rem; cursor: pointer;
    }
    .btn-primary { background: var(--primary); color: #fff; font-size: 0.95rem; padding: 10px 20px; }
    .btn-secondary { background: #e2e8f0; color: #0f172a; }
    .btn-danger { background: #fee2e2; color: #b91c1c; padding: 4px 8px; font-size: 0.78rem; }
    .notice {
      background: var(--warn-bg); border-left: 4px solid var(--warn-border);
      padding: 10px 14px; border-radius: 6px; font-size: 0.86rem; margin-bottom: 14px;
    }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 14px; }
    .kpi { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
    .kpi .val { font-size: 1.3rem; font-weight: 700; color: var(--primary); }
    .kpi .lbl { font-size: 0.8rem; color: var(--muted); }
    svg { width: 100%; height: auto; background: #fff; border: 1px solid var(--border); border-radius: 8px; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; background: #dbeafe; color: #1e40af; }
  </style>
</head>
<body>
  <header>
    <h1>Système Intelligent de Prédiction et Simulation Électrique (Sujet 10)</h1>
    <p>ENSP de Maroua — Comparaison de scénarios prospectifs à partir de l'historique, des équipements et du climat</p>
  </header>

  <div class="container">
    <div class="notice">
      <strong>Point de vigilance :</strong> Les modèles ML/DL (Régression Linéaire, MLP PyTorch, Random Forest) sont entraînés sur les données réelles nettoyées REFIT.
      Les profils climatiques camerounais (Maroua, Yaoundé, Douala) constituent une <strong>couche contextuelle simulée</strong>.
      Toute projection future est une <strong>estimation conditionnelle</strong> aux hypothèses saisies.
    </div>

    <div class="grid">
      <div class="card">
        <h2>1. Contexte, Modèle et Historique de Relevés</h2>
        <div class="row-inline">
          <div>
            <label>Localité / Climat</label>
            <select id="locality"></select>
          </div>
          <div>
            <label>Modèle prédictif</label>
            <select id="modelName">
              <option value="MLP_PyTorch">MLP PyTorch (Deep Learning)</option>
              <option value="RandomForest">Random Forest</option>
              <option value="LinearRegression">Régression Linéaire</option>
            </select>
          </div>
        </div>
        <div class="row-inline">
          <div>
            <label>Mois de départ</label>
            <input type="month" id="startMonth" value="2026-02" />
          </div>
          <div>
            <label>Horizon (mois)</label>
            <input type="number" id="horizonMonths" value="12" min="1" max="24" />
          </div>
        </div>

        <label>Relevés de compteur (Date &amp; Index kWh)</label>
        <table id="readingsTable">
          <thead><tr><th>Date</th><th>Index (kWh)</th><th>Coeff</th><th></th></tr></thead>
          <tbody></tbody>
        </table>
        <div style="margin-top:8px;">
          <button class="btn btn-secondary" onclick="addReadingRow()">+ Ajouter un relevé</button>
        </div>
      </div>

      <div class="card">
        <h2>2. Équipements initiaux du logement</h2>
        <table id="appsTable">
          <thead><tr><th>Appareil</th><th>Puissance (W)</th><th>Heures/j</th><th>Catégorie</th><th>Clim.</th><th></th></tr></thead>
          <tbody></tbody>
        </table>
        <div style="margin-top:8px;">
          <button class="btn btn-secondary" onclick="addApplianceRow()">+ Ajouter un appareil</button>
        </div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>3A. Événements futurs — Scénario A (Référence)</h2>
        <label>Nom du Scénario A</label>
        <input type="text" id="scAName" value="Scénario A : Climatiseur toute l'année" />
        <table id="eventsATable">
          <thead><tr><th>Mois</th><th>Action</th><th>Appareil</th><th>W (si ajout)</th><th>h/j</th><th></th></tr></thead>
          <tbody></tbody>
        </table>
        <div style="margin-top:8px;">
          <button class="btn btn-secondary" onclick="addEventRow('eventsATable')">+ Événement Scénario A</button>
        </div>
      </div>

      <div class="card">
        <h2>3B. Événements futurs — Scénario B (Alternatif)</h2>
        <label>Nom du Scénario B</label>
        <input type="text" id="scBName" value="Scénario B : Clim arrêtée juil.–sept. &amp; déc.–jan." />
        <table id="eventsBTable">
          <thead><tr><th>Mois</th><th>Action</th><th>Appareil</th><th>W (si ajout)</th><th>h/j</th><th></th></tr></thead>
          <tbody></tbody>
        </table>
        <div style="margin-top:8px;">
          <button class="btn btn-secondary" onclick="addEventRow('eventsBTable')">+ Événement Scénario B</button>
        </div>
      </div>
    </div>

    <div style="text-align:center; margin-bottom: 18px;">
      <button class="btn btn-primary" onclick="runSimulation()">Lancer la simulation et comparer les scénarios</button>
    </div>

    <div id="resultsCard" class="card" style="display:none;">
      <h2>4. Comparaison Prospective Mois par Mois <span id="modelBadge" class="pill"></span></h2>
      <div class="kpi-grid" id="kpiGrid"></div>
      <div id="chartBox"></div>
      <table id="compTable">
        <thead></thead>
        <tbody></tbody>
      </table>
      <p id="disclaimerText" style="font-size:0.82rem; color:#475569; margin-top:10px;"></p>
    </div>

    <div class="card">
      <h2>5. Rappel des performances réelles sur le jeu de test REFIT (593 jours)</h2>
      <table id="benchTable">
        <thead>
          <tr>
            <th>Modèle</th>
            <th>1-step MAE (kWh/j)</th>
            <th>1-step RMSE (kWh/j)</th>
            <th>1-step R²</th>
            <th>Rollout Multi-mois MAE (kWh/mois)</th>
            <th>Rollout Multi-mois RMSE (kWh/mois)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <script>
    const INITIAL_CONFIG = __INITIAL_DATA__;

    function initPage() {
      const locSel = document.getElementById("locality");
      INITIAL_CONFIG.localities.forEach(loc => {
        const opt = document.createElement("option");
        opt.value = loc; opt.textContent = loc;
        if (loc.startsWith("Maroua")) opt.selected = true;
        locSel.appendChild(opt);
      });

      [
        ["2025-11-01", 1200, 1.0],
        ["2025-12-01", 1560, 1.0],
        ["2026-01-01", 1932, 1.0]
      ].forEach(r => addReadingRow(r[0], r[1], r[2]));

      [
        ["Réfrigérateur", 120, 10, "cyclic_baseload", true],
        ["Éclairage & Veilles", 80, 6, "always_on_standby", false],
        ["Ventilateur", 65, 8, "intermittent_medium", true],
        ["Climatiseur (1.5 CV)", 1350, 6, "intermittent_heavy", true]
      ].forEach(a => addApplianceRow(a[0], a[1], a[2], a[3], a[4]));

      [
        ["2026-07", "pause", "Climatiseur (1.5 CV)", 0, 0],
        ["2026-10", "resume", "Climatiseur (1.5 CV)", 0, 0],
        ["2026-12", "pause", "Climatiseur (1.5 CV)", 0, 0]
      ].forEach(e => addEventRow("eventsBTable", e[0], e[1], e[2], e[3], e[4]));

      const benchBody = document.querySelector("#benchTable tbody");
      Object.entries(INITIAL_CONFIG.metrics.models).forEach(([m, vals]) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${m}</strong></td>
          <td>${vals.daily_1step.mae}</td>
          <td>${vals.daily_1step.rmse}</td>
          <td>${vals.daily_1step.r2}</td>
          <td>${vals.monthly_rollout_multimonth.mae}</td>
          <td>${vals.monthly_rollout_multimonth.rmse}</td>`;
        benchBody.appendChild(tr);
      });
    }

    function addReadingRow(d="2026-01-15", idx=2100, coeff=1.0) {
      const tb = document.querySelector("#readingsTable tbody");
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><input type="date" value="${d}" /></td>
        <td><input type="number" step="0.1" value="${idx}" /></td>
        <td><input type="number" step="0.1" value="${coeff}" /></td>
        <td><button class="btn btn-danger" onclick="this.closest('tr').remove()">X</button></td>`;
      tb.appendChild(tr);
    }

    function addApplianceRow(name="Nouvel appareil", w=500, h=2, cat="intermittent_medium", clim=false) {
      const tb = document.querySelector("#appsTable tbody");
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><input type="text" value="${name}" /></td>
        <td><input type="number" step="10" value="${w}" /></td>
        <td><input type="number" step="0.2" min="0" max="24" value="${h}" /></td>
        <td><select>
          <option value="intermittent_heavy" ${cat==="intermittent_heavy"?"selected":""}>Gros appareil</option>
          <option value="cyclic_baseload" ${cat==="cyclic_baseload"?"selected":""}>Cyclique (froid)</option>
          <option value="intermittent_medium" ${cat==="intermittent_medium"?"selected":""}>Moyen</option>
          <option value="always_on_standby" ${cat==="always_on_standby"?"selected":""}>Veille/continu</option>
        </select></td>
        <td style="text-align:center;"><input type="checkbox" style="width:auto;" ${clim?"checked":""} /></td>
        <td><button class="btn btn-danger" onclick="this.closest('tr').remove()">X</button></td>`;
      tb.appendChild(tr);
    }

    function addEventRow(tableId, month="2026-04", action="add", app="Congélateur", w=150, h=9) {
      const tb = document.querySelector(`#${tableId} tbody`);
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><input type="month" value="${month}" /></td>
        <td><select>
          <option value="add" ${action==="add"?"selected":""}>Ajout</option>
          <option value="pause" ${action==="pause"?"selected":""}>Arrêt temp.</option>
          <option value="resume" ${action==="resume"?"selected":""}>Reprise</option>
          <option value="remove" ${action==="remove"?"selected":""}>Retrait</option>
        </select></td>
        <td><input type="text" value="${app}" /></td>
        <td><input type="number" step="10" value="${w}" /></td>
        <td><input type="number" step="0.2" value="${h}" /></td>
        <td><button class="btn btn-danger" onclick="this.closest('tr').remove()">X</button></td>`;
      tb.appendChild(tr);
    }

    function collectTableEvents(tableId) {
      return Array.from(document.querySelectorAll(`#${tableId} tbody tr`)).map(tr => {
        const inputs = tr.querySelectorAll("input, select");
        return {
          month: inputs[0].value,
          action: inputs[1].value,
          appliance_name: inputs[2].value,
          power_w: parseFloat(inputs[3].value || 0),
          hours_per_day: parseFloat(inputs[4].value || 0),
          category: parseFloat(inputs[3].value || 0) >= 800 ? "intermittent_heavy" : "intermittent_medium",
          climate_sensitive: true
        };
      });
    }

    async function runSimulation() {
      const readings = Array.from(document.querySelectorAll("#readingsTable tbody tr")).map(tr => {
        const inp = tr.querySelectorAll("input");
        return { reading_date: inp[0].value, index_kwh: parseFloat(inp[1].value), meter_coeff: parseFloat(inp[2].value || 1) };
      });
      const appliances = Array.from(document.querySelectorAll("#appsTable tbody tr")).map(tr => {
        const inp = tr.querySelectorAll("input, select");
        return {
          name: inp[0].value,
          power_w: parseFloat(inp[1].value),
          hours_per_day: parseFloat(inp[2].value),
          category: inp[3].value,
          climate_sensitive: inp[4].checked
        };
      });

      const payload = {
        locality: document.getElementById("locality").value,
        model_name: document.getElementById("modelName").value,
        start_month: document.getElementById("startMonth").value,
        horizon_months: parseInt(document.getElementById("horizonMonths").value, 10),
        readings,
        appliances,
        scenario_a: { name: document.getElementById("scAName").value, events: collectTableEvents("eventsATable") },
        scenario_b: { name: document.getElementById("scBName").value, events: collectTableEvents("eventsBTable") }
      };

      const resp = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (!resp.ok) {
        alert("Erreur: " + (data.error || "Simulation impossible"));
        return;
      }
      renderResults(data);
    }

    function renderResults(data) {
      document.getElementById("resultsCard").style.display = "block";
      document.getElementById("modelBadge").textContent = data.model_name;
      const sc1 = data.scenarios[0], sc2 = data.scenarios[1];
      const diff = (sc2.total_horizon_kwh - sc1.total_horizon_kwh).toFixed(2);

      document.getElementById("kpiGrid").innerHTML = `
        <div class="kpi"><div class="val">${sc1.total_horizon_kwh} kWh</div><div class="lbl">${sc1.scenario_name}</div></div>
        <div class="kpi"><div class="val" style="color:#0f766e;">${sc2.total_horizon_kwh} kWh</div><div class="lbl">${sc2.scenario_name}</div></div>
        <div class="kpi"><div class="val" style="color:${diff <= 0 ? '#15803d' : '#b91c1c'};">${diff > 0 ? '+' : ''}${diff} kWh</div><div class="lbl">Écart Scénario B vs Scénario A</div></div>
      `;

      renderChart(data.comparison_table, sc1.scenario_name, sc2.scenario_name);

      const thead = document.querySelector("#compTable thead");
      const tbody = document.querySelector("#compTable tbody");
      thead.innerHTML = `<tr><th>Mois</th><th>Temp. réf (°C)</th><th>${sc1.scenario_name} (kWh)</th><th>${sc2.scenario_name} (kWh)</th><th>Écart (kWh)</th><th>Événements Scénario B</th></tr>`;
      tbody.innerHTML = "";
      data.comparison_table.forEach((row, idx) => {
        const evB = sc2.monthly[idx].events;
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${row.month}</td><td>${row.temp_ref_c} °C</td>
          <td>${row[sc1.scenario_name]}</td><td>${row[sc2.scenario_name]}</td>
          <td><strong>${row.diff_sc2_vs_sc1_kwh > 0 ? '+' : ''}${row.diff_sc2_vs_sc1_kwh}</strong></td>
          <td>${evB}</td>`;
        tbody.appendChild(tr);
      });
      document.getElementById("disclaimerText").textContent = data.disclaimer;
    }

    function renderChart(rows, nameA, nameB) {
      const W = 900, H = 290, padL = 55, padR = 25, padT = 22, padB = 45;
      const vals = rows.flatMap(r => [r[nameA], r[nameB]]);
      const maxV = Math.max(...vals, 50) * 1.1;
      const xStep = (W - padL - padR) / Math.max(rows.length - 1, 1);
      const yScale = v => H - padB - (v / maxV) * (H - padT - padB);

      const ptsA = rows.map((r, i) => `${padL + i * xStep},${yScale(r[nameA])}`).join(" ");
      const ptsB = rows.map((r, i) => `${padL + i * xStep},${yScale(r[nameB])}`).join(" ");

      let grid = "";
      for (let k = 0; k <= 4; k++) {
        const val = (maxV * k) / 4;
        const y = yScale(val);
        grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" />
                 <text x="${padL - 8}" y="${y + 4}" font-size="11" text-anchor="end" fill="#475569">${val.toFixed(0)}</text>`;
      }
      const xLabels = rows.map((r, i) =>
        `<text x="${padL + i * xStep}" y="${H - 18}" font-size="11" text-anchor="middle" fill="#475569">${r.month.slice(2)}</text>`
      ).join("");
      const dotsA = rows.map((r, i) => `<circle cx="${padL + i * xStep}" cy="${yScale(r[nameA])}" r="4" fill="#1d4ed8" />`).join("");
      const dotsB = rows.map((r, i) => `<circle cx="${padL + i * xStep}" cy="${yScale(r[nameB])}" r="4" fill="#0f766e" />`).join("");

      document.getElementById("chartBox").innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          ${grid}${xLabels}
          <polyline fill="none" stroke="#1d4ed8" stroke-width="2.5" points="${ptsA}" />
          <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="${ptsB}" />
          ${dotsA}${dotsB}
          <rect x="${padL}" y="6" width="12" height="12" fill="#1d4ed8" />
          <text x="${padL + 17}" y="16" font-size="11" fill="#0f172a">${nameA}</text>
          <rect x="${padL + 290}" y="6" width="12" height="12" fill="#0f766e" />
          <text x="${padL + 307}" y="16" font-size="11" fill="#0f172a">${nameB}</text>
        </svg>`;
    }

    initPage();
  </script>
</body>
</html>
"""


class PrototypeHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the interactive UI and simulation JSON API."""

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path == "/index.html":
            init_payload = {
                "localities": list(CAMEROON_CLIMATE_PROFILES.keys()),
                "presets": DEFAULT_APPLIANCE_PRESETS,
                "metrics": METRICS,
            }
            html = HTML_PAGE.replace("__INITIAL_DATA__", json.dumps(init_payload, ensure_ascii=False))
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/simulate":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))

            readings = [MeterReading(**r) for r in body.get("readings", [])]
            appliances = [ApplianceItem(**a) for a in body.get("appliances", [])]

            def parse_events(ev_list: list[dict]) -> list[ApplianceEvent]:
                return [ApplianceEvent(**ev) for ev in ev_list if ev.get("month") and ev.get("appliance_name")]

            sc_a = ScenarioConfig(
                name=body["scenario_a"]["name"],
                start_month=body["start_month"],
                horizon_months=int(body["horizon_months"]),
                locality=body["locality"],
                initial_appliances=appliances,
                events=parse_events(body["scenario_a"].get("events", [])),
                meter_readings=readings,
            )
            sc_b = ScenarioConfig(
                name=body["scenario_b"]["name"],
                start_month=body["start_month"],
                horizon_months=int(body["horizon_months"]),
                locality=body["locality"],
                initial_appliances=appliances,
                events=parse_events(body["scenario_b"].get("events", [])),
                meter_readings=readings,
            )
            result = compare_scenarios(
                [sc_a, sc_b],
                model_name=body.get("model_name", "MLP_PyTorch"),
                models=MODELS,
            )
            self._send_json(HTTPStatus.OK, result)
        except Exception as exc:  # pragma: no cover
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    host, port = "127.0.0.1", 8050
    server = ThreadingHTTPServer((host, port), PrototypeHandler)
    print(f"Prototype prêt sur http://{host}:{port} (Ctrl+C pour quitter)")
    server.serve_forever()


if __name__ == "__main__":
    main()
