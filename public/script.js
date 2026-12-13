
const x = [1, 2, 3];
const y = x.map(value => 2 * value);

let weight = 0;
let bias = 0;
let steps = 0;
let history = [];

const $ = id => document.getElementById(id);

function predict(w, b) {
    return x.map(value => w * value + b);
}

function calculateLoss(predictions) {
    return predictions.reduce((sum, value, i) =>
        sum + (value - y[i]) ** 2, 0) / y.length;
}

function getGradients(w, b) {
    const predictions = predict(w, b);

    let dw = 0;
    let db = 0;

    predictions.forEach((value, i) => {
        const error = value - y[i];
        dw += 2 * error * x[i] / x.length;
        db += 2 * error / x.length;
    });

    return { dw, db };
}

function updateInterface() {
    const predictions = predict(weight, bias);
    const loss = calculateLoss(predictions);
    const { dw, db } = getGradients(weight, bias);
    const rate = Number($("learningRate").value);

    $("rateValue").textContent = rate.toFixed(2);
    $("epochValue").textContent = $("epochCount").value;

    $("lossValue").textContent = loss.toFixed(4);
    $("weightValue").textContent = weight.toFixed(4);
    $("biasValue").textContent = bias.toFixed(4);
    $("stepsValue").textContent = steps;

    $("weightLabel").textContent = `w = ${weight.toFixed(2)}`;
    $("biasLabel").textContent = `b = ${bias.toFixed(2)}`;
    $("predictionLabel").textContent =
        predictions.map(value => value.toFixed(1)).join(", ");

    $("dwValue").textContent = dw.toFixed(4);
    $("dbValue").textContent = db.toFixed(4);

    $("lossExplanation").textContent =
        `The average squared error is ${loss.toFixed(4)}. ` +
        (loss < 0.01
            ? "The predictions are now very close to the actual values."
            : "Training aims to make this number smaller.");

    $("gradientExplanation").textContent =
        `The current weight gradient is ${dw.toFixed(4)} and the bias gradient is ${db.toFixed(4)}. ` +
        "Gradient descent uses these values to choose the next update.";

    $("newWeight").textContent = (weight - rate * dw).toFixed(4);
    $("newBias").textContent = (bias - rate * db).toFixed(4);

    $("weightCalculation").textContent =
        `${weight.toFixed(3)} − (${rate} × ${dw.toFixed(3)})`;

    $("biasCalculation").textContent =
        `${bias.toFixed(3)} − (${rate} × ${db.toFixed(3)})`;

    $("dataRows").innerHTML = x.map((value, i) => {
        const error = predictions[i] - y[i];

        return `<tr>
            <td>${value}</td>
            <td>${y[i]}</td>
            <td>${predictions[i].toFixed(3)}</td>
            <td>${error.toFixed(3)}</td>
        </tr>`;
    }).join("");

    drawChart();
}

function trainStep() {
    const rate = Number($("learningRate").value);
    const { dw, db } = getGradients(weight, bias);

    // Backpropagation calculates gradients.
    // Gradient descent uses them to update parameters.
    weight -= rate * dw;
    bias -= rate * db;
    steps++;

    const loss = calculateLoss(predict(weight, bias));

    history.push({ step: steps, loss });

    $("teacherNote").textContent =
        `Step ${steps}: the gradients were calculated, then weight and bias were updated. ` +
        `The new loss is ${loss.toFixed(4)}.`;

    updateInterface();
}

function trainMany() {
    const count = Number($("epochCount").value);

    for (let i = 0; i < count; i++) {
        trainStep();
    }
}

function resetModel() {
    weight = 0;
    bias = 0;
    steps = 0;
    history = [];

    $("teacherNote").textContent =
        "Model reset! Start training to see how the parameters change.";

    updateInterface();
}

function drawChart() {
    const svg = $("lossChart");
    const width = 700;
    const height = 260;
    const pad = 45;

    if (history.length === 0) {
        svg.innerHTML = `
            <text x="350" y="125" text-anchor="middle"
                fill="#718078" font-size="14">
                Train the model to see its loss curve.
            </text>`;
        $("chartExplanation").textContent =
            "Each point on the curve represents the loss after a training step.";
        return;
    }

    const values = history.map(item => item.loss);
    const maxLoss = Math.max(...values, 0.01);
    const minLoss = Math.min(...values, 0);
    const range = maxLoss - minLoss || 1;

    const point = (value, index) => {
        const px = pad + index / Math.max(values.length - 1, 1) * (width - pad * 2);
        const py = height - pad - ((value - minLoss) / range) * (height - pad * 2);
        return `${px},${py}`;
    };

    const grid = [0, 1, 2, 3, 4].map(i => {
        const yy = pad + i * (height - pad * 2) / 4;
        return `<line class="chart-grid" x1="${pad}" y1="${yy}"
            x2="${width - pad}" y2="${yy}" />`;
    }).join("");

    const points = values.map(point).join(" ");
    const dots = values.map((value, i) => {
        const [cx, cy] = point(value, i).split(",");
        return `<circle class="chart-dot" cx="${cx}" cy="${cy}" r="3" />`;
    }).join("");

    svg.innerHTML = `
        ${grid}
        <polyline class="chart-line" points="${points}" />
        ${dots}
        <text x="${pad}" y="20" fill="#718078" font-size="12">
            Loss: ${values[values.length - 1].toFixed(4)}
        </text>
        <text x="${width / 2}" y="${height - 7}"
            text-anchor="middle" fill="#718078" font-size="12">
            Training step
        </text>
    `;

    $("chartExplanation").textContent =
        values.length > 1 && values[values.length - 1] < values[0]
            ? "The loss has decreased overall. The model is learning from its errors."
            : "Observe how the loss changes as the model updates its parameters. A high learning rate may cause it to increase.";
}

$("learningRate").addEventListener("input", updateInterface);
$("epochCount").addEventListener("input", updateInterface);
$("trainBtn").addEventListener("click", trainMany);
$("stepBtn").addEventListener("click", trainStep);
$("resetBtn").addEventListener("click", resetModel);

updateInterface();


/* 3D LOSS LANDSCAPE */

const landscape = {
    x: 2.5,
    y: 2,
    path: [],
    timer: null
};

function landscapeLoss(x, y) {
    return x * x + y * y;
}

function makeLandscapeSurface() {
    const values = [];
    const heights = [];

    for (let i = -3; i <= 3.001; i += 0.2) {
        values.push(Number(i.toFixed(2)));
    }

    for (const y of values) {
        heights.push(values.map(x => landscapeLoss(x, y)));
    }

    return { values, heights };
}

function drawLandscape() {
    if (!window.Plotly) {
        $("landscapePlot").textContent =
            "Plotly could not load. Check your internet connection.";
        return;
    }

    const { values, heights } = makeLandscapeSurface();
    const path = landscape.path;

    const surface = {
        type: "surface",
        x: values,
        y: values,
        z: heights,
        colorscale: [
            [0, "#fff0b8"],
            [0.4, "#ffad70"],
            [1, "#c83258"]
        ],
        opacity: 0.92,
        showscale: false,
        hovertemplate:
            "Parameter 1: %{x:.2f}<br>" +
            "Parameter 2: %{y:.2f}<br>" +
            "Loss: %{z:.2f}<extra></extra>"
    };

    const pathTrace = {
        type: "scatter3d",
        mode: "lines+markers",
        x: path.map(p => p.x),
        y: path.map(p => p.y),
        z: path.map(p => p.loss),
        line: { color: "#315be8", width: 6 },
        marker: { size: 3, color: "#315be8" },
        name: "Optimization path"
    };

    const startTrace = {
        type: "scatter3d",
        mode: "markers",
        x: [path[0].x],
        y: [path[0].y],
        z: [path[0].loss],
        marker: { color: "red", size: 7 },
        name: "Start"
    };

    const currentTrace = {
        type: "scatter3d",
        mode: "markers",
        x: [landscape.x],
        y: [landscape.y],
        z: [landscapeLoss(landscape.x, landscape.y)],
        marker: { color: "#315be8", size: 6 },
        name: "Current position"
    };

    const minimumTrace = {
        type: "scatter3d",
        mode: "markers",
        x: [0],
        y: [0],
        z: [0],
        marker: {
            color: "green",
            size: 9,
            symbol: "diamond"
        },
        name: "Global minimum"
    };

    Plotly.react("landscapePlot",
        [surface, pathTrace, startTrace, currentTrace, minimumTrace],
        {
            autosize: true,
            margin: { l: 0, r: 0, t: 10, b: 0 },
            paper_bgcolor: "#ffffff",
            scene: {
                xaxis: { title: "Parameter 1 (x)", range: [-3, 3] },
                yaxis: { title: "Parameter 2 (y)", range: [-3, 3] },
                zaxis: { title: "Loss", rangemode: "tozero" },
                camera: { eye: { x: 1.6, y: 1.6, z: 1.2 } }
            },
            legend: { orientation: "h", y: 1.05 },
            showlegend: true
        },
        { responsive: true }
    );

    $("landX").textContent = landscape.x.toFixed(3);
    $("landY").textContent = landscape.y.toFixed(3);
    $("landLoss").textContent =
        landscapeLoss(landscape.x, landscape.y).toFixed(4);
}

function landscapeStep() {
    const rate = Number($("landscapeRate").value);

    // Gradient of L = x² + y² is (2x, 2y).
    landscape.x -= rate * 2 * landscape.x;
    landscape.y -= rate * 2 * landscape.y;

    landscape.path.push({
        x: landscape.x,
        y: landscape.y,
        loss: landscapeLoss(landscape.x, landscape.y)
    });

    $("landscapeExplanation").textContent =
        `Step ${landscape.path.length - 1}: the parameters moved to ` +
        `(${landscape.x.toFixed(3)}, ${landscape.y.toFixed(3)}). ` +
        `The loss is now ${landscapeLoss(landscape.x, landscape.y).toFixed(4)}.`;

    drawLandscape();
}

function resetLandscape() {
    stopLandscape();

    landscape.x = 2.5;
    landscape.y = 2;
    landscape.path = [{
        x: landscape.x,
        y: landscape.y,
        loss: landscapeLoss(landscape.x, landscape.y)
    }];

    $("landscapePlay").textContent = "▶ Run descent";
    $("landscapeExplanation").textContent =
        "The red dot is the starting point. Run gradient descent to move downhill.";

    drawLandscape();
}

function stopLandscape() {
    if (landscape.timer !== null) {
        clearInterval(landscape.timer);
        landscape.timer = null;
    }
}

function runLandscape() {
    if (landscape.timer !== null) {
        stopLandscape();
        $("landscapePlay").textContent = "▶ Resume descent";
        return;
    }

    $("landscapePlay").textContent = "⏸ Pause descent";

    landscape.timer = setInterval(() => {
        if (landscapeLoss(landscape.x, landscape.y) < 0.0001) {
            stopLandscape();
            $("landscapePlay").textContent = "✓ Minimum reached";
            $("landscapeExplanation").textContent =
                "The loss is close to zero. Gradient descent has reached the minimum!";
            return;
        }

        landscapeStep();
    }, 350);
}

$("landscapeRate").addEventListener("input", () => {
    $("landscapeRateValue").textContent =
        Number($("landscapeRate").value).toFixed(2);
});

$("landscapePlay").addEventListener("click", runLandscape);
$("landscapeStep").addEventListener("click", () => {
    stopLandscape();
    $("landscapePlay").textContent = "▶ Run descent";
    landscapeStep();
});
$("landscapeReset").addEventListener("click", resetLandscape);

resetLandscape();
