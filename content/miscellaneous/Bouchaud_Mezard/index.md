---
title: "Bouchaud-Mézard Model"
summary: "Analysis of the wealth distribution on sparse graphs."
date: 2026-02-09
tags: ["Econometrics", "Python", "API"]
image:
  caption: ''
  focal_point: Smart
---

The **Bouchaud-Mézard** model is a cornerstone of econophysics. It describes how wealth is accumulated and redistributed in a population of agents interacting on a exchange network.

The evolution of wealth $x_i$ of agent $i$ follows the following coupled SDE:
$$dx_i(t) = J \sum_{j \in \partial i} (x_j(t) - x_i(t)) dt + \sigma x_i(t) d\eta_i(t),$$
where $J \sum_{j \in \partial i} (x_j(t) - x_i(t))$ represents the exchange of wealth with neighboring agents, while $\sigma x_i(t) d\eta_i(t)$ represents the change of wealth due to investment in the stock-market. We defined $\partial i$ as the neighborood of agent $i$.

In this page you can test the model in real time. The widget shows the stationary distribution of normalized wealths. The computations are exectued by a **FastAPI** backend on **Hugging Face Spaces**.

---

## Interactive Simulator

<div style="background: #222; padding: 25px; border: 1px solid #444; border-radius: 12px; color: #ffffff; margin: 20px 0;">
    <div style="margin-bottom: 15px;">
        <label style="display: block; font-weight: bold; margin-bottom: 5px;">Agents N: <span id="val-N">500</span></label>
        <input type="range" id="param-N" min="1" max="5000" step="1" value="500" oninput="document.getElementById('val-N').innerText = this.value" style="width: 100%; cursor: pointer;">
    </div>
    <div style="margin-bottom: 15px;">
        <label style="display: block; font-weight: bold; margin-bottom: 5px;">Interaction strength (Liquidity) J: <span id="val-J">0.5</span></label>
        <input type="range" id="param-J" min="0" max="10" step="0.1" value="0.5" oninput="document.getElementById('val-J').innerText = this.value" style="width: 100%; cursor: pointer;">
    </div>
    <div style="margin-bottom: 15px;">
        <label style="display: block; font-weight: bold; margin-bottom: 5px;">Noise strength (Volatility) σ: <span id="val-sigma">0.5</span></label>
        <input type="range" id="param-sigma" min="0" max="10" step="0.1" value="0.5" oninput="document.getElementById('val-sigma').innerText = this.value" style="width: 100%; cursor: pointer;">
    </div>
    <div style="margin-bottom: 20px;">
        <label style="display: block; font-weight: bold; margin-bottom: 5px;">Network Type</label>
        <select id="param-graph" style="width: 100%; padding: 8px; border-radius: 4px; border: 1px solid #555; background: #333; color: #fff;">
            <option value="random_regular">Random Regular</option>
            <option value="erdos_renyi">Erdős-Rényi</option>
            <option value="watts_strogatz">Watts-Strogatz</option>
        </select>
    </div>
    <div style="margin-bottom: 15px;">
        <label style="display: block; font-weight: bold; margin-bottom: 5px;">Average connectivity k: <span id="val-k">5</span></label>
        <input type="range" id="param-k" min="3" max="5000" step="1" value="5" oninput="document.getElementById('val-k').innerText = this.value" style="width: 100%; cursor: pointer;">
    </div>
    <div style="margin-bottom: 15px;">
        <label style="display: block; font-weight: bold; margin-bottom: 5px;">Iterations: <span id="val-steps">1000</span></label>
        <input type="range" id="param-steps" min="1" max="10000" step="1" value="1000" oninput="document.getElementById('val-steps').innerText = this.value" style="width: 100%; cursor: pointer;">
    </div>
    <button id="run-btn" onclick="runSimulation()" style="width: 100%; padding: 12px; background: #28a745; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 16px; font-weight: bold;">
        Run Simulation
    </button>
    <p id="status" style="text-align: center; margin-top: 15px; color: #aaa; min-height: 20px;"></p>
    <img id="simulation-plot" src="" style="width: 100%; display: none; margin-top: 20px; border-radius: 8px; border: 1px solid #444;">
</div>
<script src="/js/bouchaud_mezard.js"></script>

---

## Technical Notes
The numerical integration uses the **Milstein** scheme. If the simulation does not start immediatelly, the server hosting the code could be "awakening": please try to run it again after few minutes.