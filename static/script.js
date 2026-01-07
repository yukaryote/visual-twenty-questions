// API base URL - dynamically set based on current hostname
const API_URL = `${window.location.protocol}//${window.location.host}/api`;

// Game state
let currentQuestion = 0;
let maxQuestions = 20;
let isGameActive = false;

// DOM elements
const elements = {
    progress: document.getElementById('progress'),
    progressFill: document.getElementById('progress-fill'),
    status: document.getElementById('status'),
    loading: document.getElementById('loading'),
    gameArea: document.getElementById('game-area'),
    history: document.getElementById('history'),
    finalResult: document.getElementById('final-result'),
    startBtns: document.getElementsByClassName('start-btn'),
    endGameBtn: document.getElementById('end-game-btn'),
    restartBtn: document.getElementById('restart-btn'),
    optionsContainer: document.getElementById('options-container'),
    finalImg: document.getElementById('final-img'),
    chosenHistory: document.getElementById('chosen-history'),
    rejectedHistory: document.getElementById('rejected-history')
};

// Show/hide elements
function show(...els) {
    els.forEach(el => el.classList.remove('hidden'));
}

function hide(...els) {
    els.forEach(el => el.classList.add('hidden'));
}

// Update progress
function updateProgress() {
    const percentage = (currentQuestion / maxQuestions) * 100;
    elements.progressFill.style.width = `${percentage}%`;

    const progressText = document.querySelector('.progress-text');
    if (currentQuestion === 0) {
        progressText.textContent = 'Ready to start';
    } else if (currentQuestion >= maxQuestions) {
        progressText.textContent = 'Complete!';
    } else {
        progressText.textContent = `Question ${currentQuestion} of ${maxQuestions}`;
    }
}

// Show loading state
function showLoading(message = 'Generating images...') {
    elements.loading.querySelector('p').textContent = message;
    show(elements.loading);
    hide(elements.gameArea, elements.finalResult, elements.history);
}

// Update status message
function updateStatus(message) {
    elements.status.textContent = message;
}

// Display options dynamically
function displayOptions(optionImages) {
    elements.optionsContainer.innerHTML = '';

    optionImages.forEach((imgBase64, index) => {
        const optionDiv = document.createElement('div');
        optionDiv.className = 'option';

        const img = document.createElement('img');
        img.src = imgBase64;
        img.alt = `Option ${index + 1}`;

        const btn = document.createElement('button');
        btn.className = 'btn btn-primary';
        btn.textContent = `Choose ${index + 1}`;
        btn.onclick = () => chooseOption(index);

        optionDiv.appendChild(img);
        optionDiv.appendChild(btn);
        elements.optionsContainer.appendChild(optionDiv);
    });
}

// Start new game
async function startGame(datasetType, numOptions) {
    try {
        showLoading('Initializing game (may take a while)...');
        hide(...elements.startBtns, elements.finalResult, elements.history);
        updateStatus('Starting new game...');

        // Clear history
        elements.chosenHistory.innerHTML = '';
        elements.rejectedHistory.innerHTML = '';
        currentQuestion = 0;
        updateProgress();

        const response = await fetch(`${API_URL}/init`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'include',  // Enable session cookies
            body: JSON.stringify({
                dataset_type: datasetType,  // Change to 'synth_faces' for synthetic faces
                num_options: numOptions          // Change to 2, 4, or 8 based on desired options per question
            })
        });

        if (!response.ok) {
            throw new Error('Failed to start game');
        }

        const data = await response.json();

        currentQuestion = data.question;
        maxQuestions = data.max_questions;
        isGameActive = true;

        // Display options
        displayOptions(data.options);

        hide(elements.loading);
        show(elements.gameArea, elements.history, elements.endGameBtn, elements.restartBtn);
        updateProgress();
        updateStatus('Which option better matches your imagined face?');

    } catch (error) {
        console.error('Error starting game:', error);
        // Check if it's a network error
        let errorMsg = error.message;
        if (error.message === 'Load failed' || error.message.includes('fetch')) {
            errorMsg = 'Cannot connect to server. Make sure Flask backend is running on http://127.0.0.1:5000';
        }
        updateStatus(`Error: ${errorMsg}`);
        hide(elements.loading, elements.history);
        show(...elements.startBtns);
    }
}

// Make choice
async function chooseOption(choiceIndex) {
    if (!isGameActive) return;

    try {
        showLoading();
        updateStatus('Processing choice...');

        const response = await fetch(`${API_URL}/choose`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'include',  // Enable session cookies
            body: JSON.stringify({ choice: choiceIndex })
        });

        if (!response.ok) {
            throw new Error('Failed to process choice');
        }

        const data = await response.json();

        // Add to history
        addToHistory(data.chosen, data.rejected);

        if (data.status === 'complete') {
            // Game complete
            isGameActive = false;
            currentQuestion = data.question;
            updateProgress();

            elements.finalImg.src = data.final_image;

            hide(elements.loading, elements.gameArea, elements.endGameBtn);
            show(elements.finalResult, elements.restartBtn, elements.history);
            updateStatus('Game complete! Here is your face.');

        } else {
            // Continue to next question
            currentQuestion = data.question;
            updateProgress();

            // Display new options
            displayOptions(data.options);

            hide(elements.loading);
            show(elements.gameArea, elements.history, elements.endGameBtn, elements.restartBtn);
            updateStatus('Which option better matches your imagined face?');
        }

    } catch (error) {
        console.error('Error making choice:', error);
        updateStatus('Error processing choice. Please try again.');
        hide(elements.loading);
        show(elements.gameArea);
    }
}

// Add images to history
function addToHistory(chosenBase64, rejectedBase64Array) {
    // Add chosen image
    const chosenImg = document.createElement('img');
    chosenImg.src = chosenBase64;
    chosenImg.alt = 'Chosen';
    elements.chosenHistory.appendChild(chosenImg);

    // Add rejected images (may be multiple)
    if (Array.isArray(rejectedBase64Array)) {
        rejectedBase64Array.forEach(rejectedBase64 => {
            const rejectedImg = document.createElement('img');
            rejectedImg.src = rejectedBase64;
            rejectedImg.alt = 'Rejected';
            elements.rejectedHistory.appendChild(rejectedImg);
        });
    }

    // Auto-scroll to latest
    elements.chosenHistory.scrollLeft = elements.chosenHistory.scrollWidth;
    elements.rejectedHistory.scrollLeft = elements.rejectedHistory.scrollWidth;
}

// End game early - show final result with current progress
async function endGame() {
    if (!isGameActive) return;

    try {
        showLoading('Generating final image...');
        updateStatus('Ending game early...');

        const response = await fetch(`${API_URL}/end`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'include'  // Enable session cookies
        });

        if (!response.ok) {
            throw new Error('Failed to end game');
        }

        const data = await response.json();

        isGameActive = false;
        updateProgress();

        elements.finalImg.src = data.final_image;

        hide(elements.loading, elements.gameArea, elements.endGameBtn);
        show(elements.finalResult, elements.restartBtn, elements.history);
        updateStatus(`Game ended at question ${currentQuestion}. Here is your face.`);

    } catch (error) {
        console.error('Error ending game:', error);
        updateStatus('Error ending game. Please try again.');
        hide(elements.loading);
        show(elements.gameArea, elements.endGameBtn);
    }
}

// Restart game - reset to initial state
function restartGame() {
    // Reset game state
    isGameActive = false;
    currentQuestion = 0;
    maxQuestions = 20;

    // Clear history
    elements.chosenHistory.innerHTML = '';
    elements.rejectedHistory.innerHTML = '';

    // Reset UI to initial state
    hide(elements.finalResult, elements.gameArea, elements.history, elements.loading, elements.restartBtn, elements.endGameBtn);
    show(...elements.startBtns);

    // Reset progress and status
    updateProgress();
    updateStatus('Click "Start Game" to begin');
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    updateProgress();
});
