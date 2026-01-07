"""
Flask backend API for the 20 Questions Face Guessing Game.
Provides REST API endpoints for the game logic.
"""
from flask import Flask, request, jsonify, send_from_directory, session
from flask_cors import CORS
import torch
import base64
from io import BytesIO
from PIL import Image
from typing import Optional, Dict, List
import secrets
import time
import threading

from flextok.flextok_wrapper import FlexTok
from flextok.utils.demo import denormalize
from flextok.utils.misc import detect_bf16_support

from twenty_questions import (
    load_flextok_model,
    get_possible_combos,
    zhat_to_tokens,
    sample_images_per_quantization,
    convert_images_to_pil
)

# Setup PyTorch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_grad_enabled(False)

# Increase torch dynamo recompile limit to handle variable sequence lengths
import torch._dynamo
torch._dynamo.config.cache_size_limit = 20  # Increase from default 8 to 13

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app, supports_credentials=True)  # Enable CORS for frontend-backend communication

# Configure session
app.secret_key = secrets.token_hex(32)  # Generate a secure random key
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_HTTPONLY'] = True


class GameState:
    """Game state manager for a single user session."""

    def __init__(self):
        self.flextok_model: Optional[FlexTok] = None
        self.tokens_list: List[torch.Tensor] = []
        self.chosen_tokens: List[torch.Tensor] = []
        self.chosen_images: List[Image.Image] = []
        self.rejected_images: List[Image.Image] = []
        self.current_question = 0
        self.max_questions = 20
        self.num_samples_per_quantization = 1
        self.num_options = 8  # Number of options per question (n-ary choice)
        self.enable_bf16 = detect_bf16_support()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.current_images_dict: Dict[int, torch.Tensor] = {}
        self.current_tokens: List[int] = []
        self.initialized = False
        self.current_dataset_type: Optional[str] = None
        self.current_num_options: Optional[int] = None

    def initialize_model(self,
                         dataset_type="celeba",
                         num_options=8,
                         force_reinit=False
                        ) -> Dict[str, str]:
        """Initialize the FlexTok model."""
        # Check if we need to reinitialize due to parameter change
        params_changed = (self.current_dataset_type != dataset_type or
                         self.current_num_options != num_options)

        if self.initialized and not params_changed and not force_reinit:
            return {"status": "already_initialized"}

        if params_changed:
            print(f"Parameters changed: {self.current_dataset_type}/{self.current_num_options} -> {dataset_type}/{num_options}")
            print("Reinitializing model...")
            self.initialized = False

        fsq_level = num_options
        print("Initializing model...")
        if dataset_type == "celeba":
            if num_options == 2:
                ckpt_path = "/home/iyu/ml-flextok/checkpoints/celeba_d18_fsq_2/20251130/checkpoint_best.pt"
            elif num_options == 4:
                ckpt_path = "/home/iyu/ml-flextok/checkpoints/celeba_d18_fsq_4/20251202/checkpoint_best.pt"
            elif num_options == 8:
                ckpt_path = "/home/iyu/ml-flextok/checkpoints/celeba_d18_fsq_8/20251202/checkpoint_best.pt"
            else:
                raise ValueError("Unsupported num_options for celeba. Choose 2, 4, or 8.")
        elif dataset_type == "synth_faces":
            if num_options == 8:
                ckpt_path = "/home/iyu/ml-flextok/checkpoints/synth_d18_fsq_8/20251215/checkpoint_best.pt"
            else:
                raise ValueError("Unsupported num_options for synth_faces. Choose 8.")
        else:
            raise ValueError("Unsupported dataset_type. Choose 'celeba' or 'synth_faces'.")
        self.flextok_model = load_flextok_model(
            model_name='EPFL-VILAB/flextok_d18_d18_in1k',
            bf16=self.enable_bf16,
            ckpt_path=ckpt_path,
            fsq_level=[fsq_level]
        )

        # Get all possible tokens
        all_zhats = get_possible_combos(self.flextok_model).to(self.device)
        self.tokens_list = zhat_to_tokens(self.flextok_model, all_zhats).unsqueeze(-1)

        # DEBUG: change last one to [[1]] instead of [[2]]
        self.tokens_list[-1] = torch.tensor([[fsq_level - 1]], device=self.tokens_list[-1].device)
        self.tokens_list = list(self.tokens_list.split(1))
        print(f"Possible tokens prepared. Count: {len(self.tokens_list)}")
        self.initialized = True
        self.current_dataset_type = dataset_type
        self.current_num_options = num_options
        self.num_options = num_options  # Update the instance variable
        print(f"Initialized with {len(self.tokens_list)} possible tokens")
        return {"status": "success", "num_tokens": len(self.tokens_list)}

    def reset_game(self):
        """Reset game state for a new game."""
        self.chosen_tokens = []
        self.chosen_images = []
        self.rejected_images = []
        self.current_question = 0
        self.current_images_dict = {}
        self.current_tokens = []

    def generate_question(self):
        """Generate images for the current question."""
        if not self.initialized:
            raise ValueError("Model not initialized")

        self.current_question += 1

        # Sample images from tokens (limit to num_options)
        tokens_to_sample = self.tokens_list[:self.num_options]

        images_dict = sample_images_per_quantization(
            self.flextok_model,
            tokens_to_sample,
            num_samples_per_quantization=self.num_samples_per_quantization,
            condition_tokens=self.chosen_tokens,
            bf16=self.enable_bf16
        )

        self.current_images_dict = images_dict
        self.current_tokens = list(images_dict.keys())

        # Convert to PIL images for all options
        option_images = []
        for i in range(len(self.current_tokens)):
            img = convert_images_to_pil(images_dict[self.current_tokens[i]][0])[0]
            option_images.append(img)

        return option_images

    def make_choice(self, choice_idx: int):
        """Process user's choice."""

        # Save the chosen token and image
        chosen_token = self.current_tokens[choice_idx]
        chosen_image_tensor = self.current_images_dict[chosen_token]
        chosen_image_pil = convert_images_to_pil(chosen_image_tensor[0])[0]

        self.chosen_tokens.append(
            torch.tensor([[chosen_token]], device=self.tokens_list[0].device)
        )
        self.chosen_images.append(chosen_image_pil)

        # Save all rejected images (all options except the chosen one)
        rejected_images = []
        for i, token in enumerate(self.current_tokens):
            if i != choice_idx:
                rejected_image_tensor = self.current_images_dict[token]
                rejected_image_pil = convert_images_to_pil(rejected_image_tensor[0])[0]
                rejected_images.append(rejected_image_pil)
                self.rejected_images.append(rejected_image_pil)

        return chosen_image_pil, rejected_images


# Dictionary to store game states per session
game_states: Dict[str, GameState] = {}
# Track last activity time for each session
session_last_activity: Dict[str, float] = {}
# Lock for thread-safe access to game states
game_states_lock = threading.Lock()

# Configuration
SESSION_TIMEOUT_SECONDS = 3600  # 1 hour of inactivity
MAX_CONCURRENT_SESSIONS = 100  # Maximum number of concurrent sessions
CLEANUP_INTERVAL_SECONDS = 300  # Run cleanup every 5 minutes


def cleanup_stale_sessions():
    """Remove inactive sessions to free memory."""
    current_time = time.time()
    with game_states_lock:
        stale_sessions = [
            session_id for session_id, last_active in session_last_activity.items()
            if current_time - last_active > SESSION_TIMEOUT_SECONDS
        ]

        for session_id in stale_sessions:
            if session_id in game_states:
                print(f"Cleaning up stale session: {session_id}")
                del game_states[session_id]
                del session_last_activity[session_id]

        if stale_sessions:
            print(f"Cleaned up {len(stale_sessions)} stale session(s). Active sessions: {len(game_states)}")


def cleanup_task():
    """Background task to periodically clean up stale sessions."""
    while True:
        time.sleep(CLEANUP_INTERVAL_SECONDS)
        cleanup_stale_sessions()


def get_game_state() -> GameState:
    """Get or create a game state for the current session."""
    # Get or create session ID
    if 'session_id' not in session:
        session['session_id'] = secrets.token_hex(16)

    session_id = session['session_id']

    with game_states_lock:
        # Update last activity time
        session_last_activity[session_id] = time.time()

        # Check if we've hit max concurrent sessions
        if session_id not in game_states and len(game_states) >= MAX_CONCURRENT_SESSIONS:
            # Try to clean up stale sessions first
            cleanup_stale_sessions()

            # If still at max, raise an error
            if len(game_states) >= MAX_CONCURRENT_SESSIONS:
                raise RuntimeError(f"Maximum concurrent sessions ({MAX_CONCURRENT_SESSIONS}) reached. Please try again later.")

        # Create game state if it doesn't exist for this session
        if session_id not in game_states:
            print(f"Creating new session: {session_id}. Total active: {len(game_states) + 1}")
            game_states[session_id] = GameState()

        return game_states[session_id]


def image_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"


# API Routes

@app.route('/')
def index():
    """Serve the main HTML page."""
    return send_from_directory('static', 'index.html')


@app.route('/api/init', methods=['POST'])
def init_game():
    """Initialize the model and start a new game."""
    try:
        # Get game state for this session
        game_state = get_game_state()

        # Initialize model if needed
        data = request.json
        dataset_type = data.get('dataset_type', 'celeba')  # 'celeba' or 'synth_faces'
        num_options = data.get('num_options', 8)

        # Always try to initialize - it will reinitialize if parameters changed
        result = game_state.initialize_model(dataset_type=dataset_type, num_options=num_options)
        if result["status"] not in ["success", "already_initialized"]:
            return jsonify({"error": "Failed to initialize model"}), 500

        # Reset game state
        game_state.reset_game()

        # Generate first question
        option_images = game_state.generate_question()

        # Create response with all options
        response = {
            "status": "success",
            "question": 1,
            "max_questions": game_state.max_questions,
            "num_options": game_state.num_options,
            "options": [image_to_base64(img) for img in option_images]
        }

        return jsonify(response)

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in init_game: {e}")
        print(error_details)
        return jsonify({"error": str(e), "details": error_details}), 500


@app.route('/api/choose', methods=['POST'])
def make_choice():
    """Process user's choice and get next question."""
    try:
        # Get game state for this session
        game_state = get_game_state()

        data = request.json
        choice_idx = data.get('choice')  # Integer index (0, 1, 2, ...)

        if not isinstance(choice_idx, int) or choice_idx < 0 or choice_idx >= game_state.num_options:
            return jsonify({"error": f"Invalid choice. Must be 0-{game_state.num_options-1}"}), 400

        # Record the choice
        chosen_img, rejected_imgs = game_state.make_choice(choice_idx)

        # Check if game is complete
        if game_state.current_question >= game_state.max_questions:
            return jsonify({
                "status": "complete",
                "question": game_state.current_question,
                "chosen": image_to_base64(chosen_img),
                "rejected": [image_to_base64(img) for img in rejected_imgs],
                "final_image": image_to_base64(game_state.chosen_images[-1]),
                "chosen_history": [image_to_base64(img) for img in game_state.chosen_images],
                "rejected_history": [image_to_base64(img) for img in game_state.rejected_images]
            })

        # Generate next question
        option_images = game_state.generate_question()

        return jsonify({
            "status": "continue",
            "question": game_state.current_question,
            "max_questions": game_state.max_questions,
            "num_options": game_state.num_options,
            "chosen": image_to_base64(chosen_img),
            "rejected": [image_to_base64(img) for img in rejected_imgs],
            "options": [image_to_base64(img) for img in option_images]
        })

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in make_choice: {e}")
        print(error_details)
        return jsonify({"error": str(e), "details": error_details}), 500


@app.route('/api/end', methods=['POST'])
def end_game():
    """End the game early and return the final image based on current progress."""
    try:
        # Get game state for this session
        game_state = get_game_state()

        if not game_state.initialized:
            return jsonify({"error": "Game not initialized"}), 400

        if game_state.current_question == 0:
            return jsonify({"error": "No choices made yet"}), 400

        # Get the last chosen image as the final result
        final_image = game_state.chosen_images[-1] if game_state.chosen_images else None

        if final_image is None:
            return jsonify({"error": "No image to show"}), 400

        return jsonify({
            "status": "ended",
            "final_image": image_to_base64(final_image),
            "questions_answered": game_state.current_question,
            "chosen_history": [image_to_base64(img) for img in game_state.chosen_images],
            "rejected_history": [image_to_base64(img) for img in game_state.rejected_images]
        })

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Error in end_game: {e}")
        print(error_details)
        return jsonify({"error": str(e), "details": error_details}), 500


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current game status."""
    # Get game state for this session
    game_state = get_game_state()

    return jsonify({
        "initialized": game_state.initialized,
        "current_question": game_state.current_question,
        "max_questions": game_state.max_questions,
        "num_options": game_state.num_options,
        "device": game_state.device
    })


@app.route('/api/server-stats', methods=['GET'])
def get_server_stats():
    """Get server statistics (active sessions, etc.)."""
    with game_states_lock:
        active_sessions = len(game_states)
        oldest_session_age = None
        if session_last_activity:
            oldest_time = min(session_last_activity.values())
            oldest_session_age = int(time.time() - oldest_time)

    return jsonify({
        "active_sessions": active_sessions,
        "max_sessions": MAX_CONCURRENT_SESSIONS,
        "session_timeout_seconds": SESSION_TIMEOUT_SECONDS,
        "oldest_session_age_seconds": oldest_session_age
    })


if __name__ == '__main__':
    # Start background cleanup task
    cleanup_thread = threading.Thread(target=cleanup_task, daemon=True)
    cleanup_thread.start()
    print(f"Started session cleanup task (runs every {CLEANUP_INTERVAL_SECONDS}s, timeout: {SESSION_TIMEOUT_SECONDS}s)")

    # For production, use a proper WSGI server like gunicorn
    # Example: gunicorn -w 4 -b 0.0.0.0:5000 app:app
    import os
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug)
