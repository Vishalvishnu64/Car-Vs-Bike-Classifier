// Main Dashboard JavaScript Controller
document.addEventListener('DOMContentLoaded', () => {
    // Initialize Lucide Icons
    lucide.createIcons();

    // App State
    let datasetStats = null;
    let evaluationData = null;
    let trainingHistory = null;
    let pollInterval = null;
    let selectedImageFile = null;

    // Charts instances
    let dashDistChart = null;
    let dashHistoryChart = null;
    let datasetBarChart = null;
    let trainAccChart = null;
    let trainLossChart = null;

    // DOM Elements
    const navItems = document.querySelectorAll('.nav-item');
    const tabPanes = document.querySelectorAll('.tab-pane');
    const pageTitle = document.getElementById('page-title');
    const btnRefresh = document.getElementById('btn-refresh');

    // Navigation Tab Switching
    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const targetTab = item.getAttribute('data-tab');
            navItems.forEach(n => n.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            item.classList.add('active');
            document.getElementById(`pane-${targetTab}`).classList.add('active');

            const tabTitles = {
                'dashboard': 'Dashboard Overview',
                'dataset': 'Dataset Explorer & Split',
                'training': 'Model Training & Progress',
                'evaluation': 'Unseen Test Evaluation Dashboard',
                'predict': 'Live Image Prediction'
            };
            pageTitle.textContent = tabTitles[targetTab] || 'Dashboard';
        });
    });

    btnRefresh.addEventListener('click', () => {
        loadDatasetInfo();
        loadEvaluationData();
        loadPredictionHistory();
    });

    // -------------------------------------------------------------
    // 1. DATASET LOADING & VISUALIZATION
    // -------------------------------------------------------------
    async function loadDatasetInfo() {
        try {
            const res = await fetch('/api/dataset');
            const json = await res.json();
            if (json.success) {
                datasetStats = json.stats;
                const splitInfo = json.split_info;

                // Update Dashboard values
                document.getElementById('dash-total-img').textContent = datasetStats.total_images.toLocaleString();
                
                // Update Dataset Tab values
                const counts = datasetStats.class_counts;
                document.getElementById('ds-bike-count').textContent = (counts.Bike || 0).toLocaleString();
                document.getElementById('ds-car-count').textContent = (counts.Car || 0).toLocaleString();
                document.getElementById('ds-valid-count').textContent = datasetStats.total_images.toLocaleString();
                document.getElementById('ds-invalid-count').textContent = `${datasetStats.invalid_images} Invalid/Corrupt File(s)`;

                // Split counts
                document.getElementById('split-train-count').textContent = splitInfo.train_count.toLocaleString();
                document.getElementById('split-val-count').textContent = splitInfo.val_count.toLocaleString();
                document.getElementById('split-test-count').textContent = splitInfo.test_count.toLocaleString();

                document.getElementById('split-train-breakdown').textContent = 
                    `Bike: ${splitInfo.train_class_counts.Bike || 0} | Car: ${splitInfo.train_class_counts.Car || 0}`;
                document.getElementById('split-val-breakdown').textContent = 
                    `Bike: ${splitInfo.val_class_counts.Bike || 0} | Car: ${splitInfo.val_class_counts.Car || 0}`;
                document.getElementById('split-test-breakdown').textContent = 
                    `Bike: ${splitInfo.test_class_counts.Bike || 0} | Car: ${splitInfo.test_class_counts.Car || 0}`;

                renderDatasetCharts(counts);
            }
        } catch (err) {
            console.error("Error loading dataset:", err);
        }
    }

    function renderDatasetCharts(counts) {
        const labels = ['Bike', 'Car'];
        const values = [counts.Bike || 0, counts.Car || 0];

        // Dashboard Doughnut Chart
        const ctxDash = document.getElementById('dash-dist-chart').getContext('2d');
        if (dashDistChart) dashDistChart.destroy();
        dashDistChart = new Chart(ctxDash, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: values,
                    backgroundColor: ['#06b6d4', '#8b5cf6'],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8' } }
                }
            }
        });

        // Dataset Bar Chart
        const ctxBar = document.getElementById('dataset-bar-chart').getContext('2d');
        if (datasetBarChart) datasetBarChart.destroy();
        datasetBarChart = new Chart(ctxBar, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Image Count',
                    data: values,
                    backgroundColor: ['#06b6d4', '#8b5cf6'],
                    borderRadius: 8
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                },
                plugins: { legend: { display: false } }
            }
        });
    }

    // -------------------------------------------------------------
    // 2. EVALUATION METRICS & CONFUSION MATRIX
    // -------------------------------------------------------------
    async function loadEvaluationData() {
        try {
            const res = await fetch('/api/evaluation');
            const json = await res.json();
            if (json.success) {
                const statusChip = document.getElementById('model-status-chip');
                if (json.model_exists) {
                    statusChip.className = 'model-status-chip ready';
                    statusChip.querySelector('.status-text').textContent = 'Model Trained & Ready';
                } else {
                    statusChip.className = 'model-status-chip none';
                    statusChip.querySelector('.status-text').textContent = 'No Trained Model';
                }

                if (json.evaluation) {
                    evaluationData = json.evaluation;
                    renderMetricsDashboard(evaluationData);
                }

                if (json.training_history) {
                    trainingHistory = json.training_history.history;
                    renderTrainingCurves(trainingHistory);
                }
            }
        } catch (err) {
            console.error("Error loading evaluation data:", err);
        }
    }

    function renderMetricsDashboard(data) {
        const metrics = data.metrics;
        document.getElementById('dash-test-acc').textContent = `${metrics.accuracy}%`;
        document.getElementById('dash-test-f1').textContent = `${metrics.f1_score}%`;

        document.getElementById('eval-acc').textContent = `${metrics.accuracy}%`;
        document.getElementById('eval-prec').textContent = `${metrics.precision}%`;
        document.getElementById('eval-rec').textContent = `${metrics.recall}%`;
        document.getElementById('eval-f1').textContent = `${metrics.f1_score}%`;

        // Confusion Matrix
        const cm = data.confusion_matrix.matrix;
        if (cm && cm.length === 2) {
            document.getElementById('cm-val-00').textContent = cm[0][0]; // Actual Bike -> Pred Bike
            document.getElementById('cm-val-01').textContent = cm[0][1]; // Actual Bike -> Pred Car
            document.getElementById('cm-val-10').textContent = cm[1][0]; // Actual Car -> Pred Bike
            document.getElementById('cm-val-11').textContent = cm[1][1]; // Actual Car -> Pred Car
        }

        // Classification Report Table
        const rep = data.classification_report;
        const tbody = document.getElementById('report-table-body');
        if (rep && tbody) {
            let html = '';
            const classes = ['Bike', 'Car'];
            classes.forEach(c => {
                if (rep[c]) {
                    html += `
                        <tr>
                            <td><strong>${c}</strong></td>
                            <td>${(rep[c].precision * 100).toFixed(1)}%</td>
                            <td>${(rep[c].recall * 100).toFixed(1)}%</td>
                            <td>${(rep[c]['f1-score'] * 100).toFixed(1)}%</td>
                            <td>${rep[c].support}</td>
                        </tr>
                    `;
                }
            });

            if (rep.accuracy !== undefined) {
                html += `
                    <tr style="background: rgba(59, 130, 246, 0.08);">
                        <td><strong>Overall Accuracy</strong></td>
                        <td colspan="3" class="text-center"><strong>${(rep.accuracy * 100).toFixed(1)}%</strong></td>
                        <td><strong>${data.test_count}</strong></td>
                    </tr>
                `;
            }

            if (rep['macro avg']) {
                html += `
                    <tr>
                        <td>Macro Average</td>
                        <td>${(rep['macro avg'].precision * 100).toFixed(1)}%</td>
                        <td>${(rep['macro avg'].recall * 100).toFixed(1)}%</td>
                        <td>${(rep['macro avg']['f1-score'] * 100).toFixed(1)}%</td>
                        <td>${rep['macro avg'].support}</td>
                    </tr>
                `;
            }

            tbody.innerHTML = html;
        }
    }

    function renderTrainingCurves(history) {
        if (!history || !history.epochs) return;

        const epochs = history.epochs;
        const trainAcc = history.train_acc;
        const valAcc = history.val_acc;
        const trainLoss = history.train_loss;
        const valLoss = history.val_loss;

        // Dashboard Summary Curve
        const ctxDashHist = document.getElementById('dash-history-chart').getContext('2d');
        if (dashHistoryChart) dashHistoryChart.destroy();
        dashHistoryChart = new Chart(ctxDashHist, {
            type: 'line',
            data: {
                labels: epochs.map(e => `Epoch ${e}`),
                datasets: [
                    { label: 'Train Acc', data: trainAcc, borderColor: '#3b82f6', tension: 0.3 },
                    { label: 'Val Acc', data: valAcc, borderColor: '#10b981', tension: 0.3 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                },
                plugins: { legend: { labels: { color: '#94a3b8' } } }
            }
        });

        // Training Tab Accuracy Chart
        const ctxAcc = document.getElementById('train-acc-chart').getContext('2d');
        if (trainAccChart) trainAccChart.destroy();
        trainAccChart = new Chart(ctxAcc, {
            type: 'line',
            data: {
                labels: epochs.map(e => `Epoch ${e}`),
                datasets: [
                    { label: 'Train Accuracy (%)', data: trainAcc, borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,0.1)', fill: true, tension: 0.3 },
                    { label: 'Val Accuracy (%)', data: valAcc, borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,0.1)', fill: true, tension: 0.3 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { title: { display: true, text: 'Accuracy vs Epoch', color: '#f8fafc' } },
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                }
            }
        });

        // Training Tab Loss Chart
        const ctxLoss = document.getElementById('train-loss-chart').getContext('2d');
        if (trainLossChart) trainLossChart.destroy();
        trainLossChart = new Chart(ctxLoss, {
            type: 'line',
            data: {
                labels: epochs.map(e => `Epoch ${e}`),
                datasets: [
                    { label: 'Train Loss', data: trainLoss, borderColor: '#f59e0b', tension: 0.3 },
                    { label: 'Val Loss', data: valLoss, borderColor: '#ef4444', tension: 0.3 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { title: { display: true, text: 'Loss vs Epoch', color: '#f8fafc' } },
                scales: {
                    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                }
            }
        });
    }

    // -------------------------------------------------------------
    // 3. MODEL TRAINING ACTION
    // -------------------------------------------------------------
    const btnStartTrain = document.getElementById('btn-start-train');
    const trainProgressBox = document.getElementById('train-progress-box');
    const trainProgressBar = document.getElementById('train-progress-bar');
    const trainEpochStatus = document.getElementById('train-epoch-status');
    const trainPct = document.getElementById('train-pct');

    btnStartTrain.addEventListener('click', async () => {
        const config = {
            img_size: document.getElementById('cfg-img-size').value,
            batch_size: document.getElementById('cfg-batch-size').value,
            epochs: document.getElementById('cfg-epochs').value,
            learning_rate: document.getElementById('cfg-lr').value,
            random_seed: document.getElementById('cfg-seed').value,
            train_ratio: 0.7, val_ratio: 0.15, test_ratio: 0.15
        };

        try {
            btnStartTrain.disabled = true;
            trainProgressBox.style.display = 'block';

            const res = await fetch('/api/train', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(config)
            });
            const json = await res.json();
            if (json.success) {
                startPollingStatus();
            } else {
                alert("Error starting training: " + json.error);
                btnStartTrain.disabled = false;
            }
        } catch (err) {
            alert("Training request failed: " + err);
            btnStartTrain.disabled = false;
        }
    });

    function startPollingStatus() {
        if (pollInterval) clearInterval(pollInterval);
        pollInterval = setInterval(async () => {
            try {
                const res = await fetch('/api/train/status');
                const json = await res.json();
                if (json.success) {
                    const st = json.data;
                    trainEpochStatus.textContent = `Status: ${st.status.toUpperCase()} (Epoch ${st.current_epoch}/${st.total_epochs})`;
                    trainPct.textContent = `${st.progress_pct}%`;
                    trainProgressBar.style.width = `${st.progress_pct}%`;

                    if (st.history && st.history.epochs.length > 0) {
                        renderTrainingCurves(st.history);
                    }

                    if (st.status === 'completed') {
                        clearInterval(pollInterval);
                        btnStartTrain.disabled = false;
                        loadEvaluationData();
                        alert("Training Completed Successfully!");
                    } else if (st.status === 'error') {
                        clearInterval(pollInterval);
                        btnStartTrain.disabled = false;
                        alert("Training Error: " + st.error_message);
                    }
                }
            } catch (e) {
                console.error("Polling status error:", e);
            }
        }, 1500);
    }

    // -------------------------------------------------------------
    // 4. IMAGE PREDICTION & DRAG AND DROP
    // -------------------------------------------------------------
    const dropZone = document.getElementById('drop-zone');
    const imageInput = document.getElementById('image-input');
    const previewBox = document.getElementById('preview-box');
    const imagePreview = document.getElementById('image-preview');
    const btnClassify = document.getElementById('btn-classify');

    dropZone.addEventListener('click', () => imageInput.click());

    imageInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFileSelected(e.target.files[0]);
        }
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = '#3b82f6';
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.style.borderColor = 'rgba(255,255,255,0.15)';
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.style.borderColor = 'rgba(255,255,255,0.15)';
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFileSelected(e.dataTransfer.files[0]);
        }
    });

    function handleFileSelected(file) {
        selectedImageFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropZone.querySelector('.drop-content').style.display = 'none';
            previewBox.style.display = 'block';
            btnClassify.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    btnClassify.addEventListener('click', async () => {
        if (!selectedImageFile) return;

        const formData = new FormData();
        formData.append('image', selectedImageFile);

        try {
            btnClassify.disabled = true;
            btnClassify.innerHTML = `<i data-lucide="loader-2" class="spin"></i> Classifying...`;
            lucide.createIcons();

            const res = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });
            const json = await res.json();
            btnClassify.disabled = false;
            btnClassify.innerHTML = `<i data-lucide="zap"></i> Classify Image`;
            lucide.createIcons();

            if (json.success) {
                renderPredictionResult(json.result);
                loadPredictionHistory();
            } else {
                alert("Prediction Error: " + json.error);
            }
        } catch (err) {
            btnClassify.disabled = false;
            btnClassify.innerHTML = `<i data-lucide="zap"></i> Classify Image`;
            lucide.createIcons();
            alert("Error sending prediction request: " + err);
        }
    });

    function renderPredictionResult(res) {
        document.querySelector('.placeholder-msg').style.display = 'none';
        const resultBox = document.getElementById('result-box');
        resultBox.style.display = 'block';

        document.getElementById('pred-final-title').textContent = `Prediction: ${res.prediction}`;
        document.getElementById('pred-final-conf').textContent = `Confidence: ${res.confidence}%`;

        const probs = res.probabilities;
        const bikeProb = probs.Bike || 0;
        const carProb = probs.Car || 0;

        document.getElementById('prob-val-bike').textContent = `${bikeProb}%`;
        document.getElementById('prob-fill-bike').style.width = `${bikeProb}%`;

        document.getElementById('prob-val-car').textContent = `${carProb}%`;
        document.getElementById('prob-fill-car').style.width = `${carProb}%`;
    }

    async function loadPredictionHistory() {
        try {
            const res = await fetch('/api/predict/history');
            const json = await res.json();
            if (json.success) {
                const history = json.history;
                const tbody = document.getElementById('history-table-body');
                if (!history || history.length === 0) {
                    tbody.innerHTML = `<tr><td colspan="6" class="text-center">No predictions recorded yet.</td></tr>`;
                    return;
                }
                let html = '';
                history.forEach(item => {
                    html += `
                        <tr>
                            <td><small>${item.timestamp || '--'}</small></td>
                            <td><small>${item.filename || 'Uploaded'}</small></td>
                            <td><strong>${item.prediction}</strong></td>
                            <td><span style="color: #10b981;">${item.confidence}%</span></td>
                            <td>${item.probabilities ? item.probabilities.Bike + '%' : '--'}</td>
                            <td>${item.probabilities ? item.probabilities.Car + '%' : '--'}</td>
                        </tr>
                    `;
                });
                tbody.innerHTML = html;
            }
        } catch (e) {
            console.error("History fetch error:", e);
        }
    }

    // Initial Load
    loadDatasetInfo();
    loadEvaluationData();
    loadPredictionHistory();
});
