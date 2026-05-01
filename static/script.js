document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const fillExampleBtn = document.getElementById('fill-example-btn');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const spinner = submitBtn.querySelector('.spinner');
    
    const resultContainer = document.getElementById('result-container');
    const predictionTitle = document.getElementById('prediction-title');
    const confidenceBar = document.getElementById('confidence-bar');
    const predictionDetails = document.getElementById('prediction-details');
    
    const errorContainer = document.getElementById('error-container');
    const errorMessage = document.getElementById('error-message');

    const exampleData = {
        "cap-shape": "x",
        "cap-surface": "s",
        "cap-color": "n",
        "bruises": "t",
        "odor": "p",
        "gill-attachment": "f",
        "gill-spacing": "c",
        "gill-size": "n",
        "gill-color": "k",
        "stalk-shape": "e",
        "stalk-root": "e",
        "stalk-surface-above-ring": "s",
        "stalk-surface-below-ring": "s",
        "stalk-color-above-ring": "w",
        "stalk-color-below-ring": "w",
        "veil-type": "p",
        "veil-color": "w",
        "ring-number": "o",
        "ring-type": "p",
        "spore-print-color": "k",
        "population": "s",
        "habitat": "u"
    };

    fillExampleBtn.addEventListener('click', () => {
        for (const [key, value] of Object.entries(exampleData)) {
            const input = document.getElementById(key);
            if (input) {
                input.value = value;
                // Add a small animation effect to show it was filled
                input.style.transform = 'scale(1.05)';
                input.style.borderColor = 'var(--primary-color)';
                setTimeout(() => {
                    input.style.transform = 'none';
                    input.style.borderColor = 'var(--border-color)';
                }, 300);
            }
        }
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Hide previous results/errors
        resultContainer.classList.add('hidden');
        errorContainer.classList.add('hidden');
        
        // Show loading state
        submitBtn.disabled = true;
        btnText.textContent = 'Analyzing...';
        spinner.classList.remove('hidden');
        
        // Gather data
        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });
            
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || 'Failed to predict mushroom edibility');
            }
            
            const result = await response.json();
            
            // Display result
            const isEdible = result.prediction.toLowerCase() === 'edible';
            
            predictionTitle.innerHTML = `
                <span>${isEdible ? '🍽️' : '☠️'}</span>
                <span class="${isEdible ? 'edible-text' : 'poisonous-text'}">
                    ${result.prediction.toUpperCase()}
                </span>
            `;
            
            // Setup confidence bar
            setTimeout(() => {
                confidenceBar.style.width = `${result.confidence}%`;
                confidenceBar.className = `confidence-bar-fill ${isEdible ? 'bg-edible' : 'bg-poisonous'}`;
            }, 50);
            
            predictionDetails.innerHTML = `
                <strong>Confidence:</strong> ${result.confidence}%<br>
                <strong>Probabilities:</strong><br>
                Edible: ${result.probabilities.edible || 0}%<br>
                Poisonous: ${result.probabilities.poisonous || 0}%
            `;
            
            resultContainer.classList.remove('hidden');
            
            // Scroll to result
            resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            
        } catch (error) {
            errorMessage.textContent = error.message;
            errorContainer.classList.remove('hidden');
        } finally {
            // Restore button state
            submitBtn.disabled = false;
            btnText.textContent = 'Predict Edibility';
            spinner.classList.add('hidden');
        }
    });
});
