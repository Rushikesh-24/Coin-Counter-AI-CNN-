import cv2
import numpy as np
import os
from collections import Counter
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import warnings
import time

warnings.filterwarnings('ignore')

# Define coin specifications
COIN_DATA = {
    'Rupee_1': {
        'value': 1,
        'display_name': 'Rs 1',
        'display_color': (255, 0, 0),
        'size_range': (15, 35),
        'color_range_hsv': [(0, 0, 120), (180, 30, 255)]  # Silver/steel
    },
    'Rupee_2': {
        'value': 2,
        'display_name': 'Rs 2',
        'display_color': (255, 255, 0),
        'size_range': (18, 38),
        'color_range_hsv': [(0, 0, 120), (180, 30, 255)]  # Silver/steel
    },
    'Rupee_5': {
        'value': 5,
        'display_name': 'Rs 5',
        'display_color': (0, 165, 255),
        'size_range': (20, 45),
        'color_range_hsv': [(15, 40, 80), (35, 255, 255)]  # Brass/golden
    },
    'Rupee_10': {
        'value': 10,
        'display_name': 'Rs 10',
        'display_color': (0, 255, 255),
        'size_range': (22, 50),
        'color_range_hsv': [(10, 30, 100), (40, 255, 255)]  # Bi-metal/golden-silver
    }
}

IMAGE_DATA_DIR = 'coin_images'
CNN_MODEL_FILE = 'coin_cnn_model.h5'
IMG_SIZE = 128  # Increased for better detail capture

# Performance settings
PROCESS_EVERY_N_FRAMES = 2
TARGET_FPS = 20

class CoinDetector:
    def __init__(self):
        self.cnn_model = None
        self.is_trained = False
        self.coin_labels = list(COIN_DATA.keys())
        self.frame_count = 0
        
        # Load or train model
        self.load_or_train_model()
    
    def load_images_from_folder(self):
        """Load all training images from the coin_images folder structure"""
        print("Loading images from coin_images folder...")
        
        images = []
        labels = []
        
        for coin_type in self.coin_labels:
            coin_dir = os.path.join(IMAGE_DATA_DIR, coin_type)
            
            if not os.path.exists(coin_dir):
                print(f"Warning: Directory {coin_dir} not found!")
                continue
            
            image_files = [f for f in os.listdir(coin_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            
            print(f"Loading {len(image_files)} images from {coin_type}...")
            
            for img_file in image_files:
                img_path = os.path.join(coin_dir, img_file)
                try:
                    img = cv2.imread(img_path)
                    if img is not None:
                        # Resize to larger size for better detail
                        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
                        
                        # Enhanced preprocessing
                        # Convert to LAB color space and apply CLAHE
                        lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
                        l, a, b = cv2.split(lab)
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                        l = clahe.apply(l)
                        enhanced = cv2.merge([l, a, b])
                        img_enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
                        
                        # Normalize
                        img_normalized = img_enhanced.astype('float32') / 255.0
                        
                        images.append(img_normalized)
                        labels.append(coin_type)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        print(f"\nTotal images loaded: {len(images)}")
        label_counts = Counter(labels)
        for coin, count in label_counts.items():
            print(f"  {COIN_DATA[coin]['display_name']}: {count} images")
        
        return np.array(images), np.array(labels)
    
    def create_cnn_model(self):
        """Create improved CNN model for coin classification"""
        model = models.Sequential([
            # Data augmentation layer
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.1),
            
            # First convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.3),
            
            # Third convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),
            layers.Dropout(0.4),
            
            # Fourth convolutional block
            layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(len(COIN_DATA), activation='softmax')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self):
        """Train the CNN model on the loaded images"""
        print("\n" + "="*50)
        print("TRAINING CNN MODEL")
        print("="*50)
        
        # Load images
        X_images, y_labels = self.load_images_from_folder()
        
        if len(X_images) == 0:
            print("\nERROR: No training images found!")
            print("Please ensure images are in the following structure:")
            print("coin_images/")
            print("  Rupee_1/")
            print("  Rupee_2/")
            print("  Rupee_5/")
            print("  Rupee_10/")
            return False
        
        # Convert labels to numeric
        label_to_num = {label: i for i, label in enumerate(self.coin_labels)}
        y_numeric = np.array([label_to_num[label] for label in y_labels])
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_images, y_numeric, 
            test_size=0.2, 
            random_state=42, 
            stratify=y_numeric
        )
        
        print(f"\nTraining set: {len(X_train)} images")
        print(f"Validation set: {len(X_val)} images")
        
        # Print class distribution
        print("\nTraining set distribution:")
        for coin_type, label_idx in label_to_num.items():
            count = np.sum(y_train == label_idx)
            print(f"  {COIN_DATA[coin_type]['display_name']}: {count} images")
        
        # Create model
        self.cnn_model = self.create_cnn_model()
        
        # Build the model before counting parameters
        self.cnn_model.build(input_shape=(None, IMG_SIZE, IMG_SIZE, 3))
        
        print(f"\nModel Parameters: {self.cnn_model.count_params():,}")
        
        # Callbacks - removed early stopping
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=0.000001,
            verbose=1
        )
        
        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
            CNN_MODEL_FILE,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
        
        # Train model - runs full 100 epochs
        print("\nTraining started...")
        print("Will train for full 100 epochs...")
        print("=" * 50)
        
        history = self.cnn_model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=16,
            validation_data=(X_val, y_val),
            callbacks=[reduce_lr, model_checkpoint],
            verbose=1
        )
        
        # Evaluate
        val_loss, val_accuracy = self.cnn_model.evaluate(X_val, y_val, verbose=0)
        print(f"\n{'='*50}")
        print(f"Training Complete!")
        print(f"Validation Accuracy: {val_accuracy*100:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        
        # Per-class accuracy
        print(f"\nPer-class validation accuracy:")
        val_predictions = self.cnn_model.predict(X_val, verbose=0)
        val_pred_labels = np.argmax(val_predictions, axis=1)
        
        for coin_type, label_idx in label_to_num.items():
            mask = y_val == label_idx
            if np.sum(mask) > 0:
                class_accuracy = np.mean(val_pred_labels[mask] == y_val[mask])
                print(f"  {COIN_DATA[coin_type]['display_name']}: {class_accuracy*100:.2f}%")
        
        print(f"{'='*50}\n")
        
        # Save model
        self.cnn_model.save(CNN_MODEL_FILE)
        print(f"Model saved to {CNN_MODEL_FILE}")
        
        self.is_trained = True
        return True
    
    def load_or_train_model(self):
        """Load existing model or train a new one"""
        if os.path.exists(CNN_MODEL_FILE):
            try:
                print(f"Loading existing model from {CNN_MODEL_FILE}...")
                self.cnn_model = tf.keras.models.load_model(CNN_MODEL_FILE)
                self.is_trained = True
                print("Model loaded successfully!")
                
                # Show model summary
                print("\nModel Summary:")
                print(f"Total parameters: {self.cnn_model.count_params():,}")
                
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Training new model...")
                self.train_model()
        else:
            print("No existing model found. Training new model...")
            self.train_model()
    
    def extract_coin_image(self, image, x, y, radius):
        """Extract coin region for CNN prediction with enhanced preprocessing"""
        size = int(radius * 2.5)
        half_size = size // 2
        
        x_start = max(0, x - half_size)
        x_end = min(image.shape[1], x + half_size)
        y_start = max(0, y - half_size)
        y_end = min(image.shape[0], y + half_size)
        
        coin_img = image[y_start:y_end, x_start:x_end]
        
        if coin_img.size == 0:
            return None
        
        # Resize to fixed size
        coin_img = cv2.resize(coin_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)
        
        # Enhanced preprocessing - same as training
        lab = cv2.cvtColor(coin_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        coin_img = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Normalize
        coin_img = coin_img.astype('float32') / 255.0
        
        return coin_img
    
    def get_dominant_color(self, image, x, y, radius):
        """Get dominant color of the coin in HSV"""
        # Extract coin region
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), radius, 255, -1)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Get mean HSV values
        h_mean = cv2.mean(hsv[:, :, 0], mask=mask)[0]
        s_mean = cv2.mean(hsv[:, :, 1], mask=mask)[0]
        v_mean = cv2.mean(hsv[:, :, 2], mask=mask)[0]
        
        return (h_mean, s_mean, v_mean)
    
    def predict_coin(self, image, x, y, radius):
        """Predict coin type using CNN with optional color validation boost"""
        if not self.is_trained:
            return 'Unknown', 0
        
        # Extract coin image
        coin_img = self.extract_coin_image(image, x, y, radius)
        if coin_img is None:
            return 'Unknown', 0
        
        # CNN prediction
        coin_img_batch = np.expand_dims(coin_img, axis=0)
        predictions = self.cnn_model.predict(coin_img_batch, verbose=0)[0]
        
        # Get top prediction
        predicted_idx = np.argmax(predictions)
        predicted_coin = self.coin_labels[predicted_idx]
        confidence = predictions[predicted_idx] * 100
        
        # Optional: Color validation boost (minor adjustment only)
        try:
            dominant_color = self.get_dominant_color(image, x, y, radius)
            color_ranges = COIN_DATA[predicted_coin]['color_range_hsv']
            
            h, s, v = dominant_color
            if (color_ranges[0][0] <= h <= color_ranges[1][0] and
                color_ranges[0][1] <= s <= color_ranges[1][1] and
                color_ranges[0][2] <= v <= color_ranges[1][2]):
                confidence = min(confidence * 1.05, 99)  # Small 5% boost for color match
        except:
            pass  # Ignore color validation errors
        
        return predicted_coin, confidence

def detect_coins(image):
    """Detect coins in the image using Hough Circle Transform"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Preprocessing
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    
    # Detect circles
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=50,
        param1=100,
        param2=40,
        minRadius=20,
        maxRadius=100
    )
    
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        return circles
    return []

def draw_results(image, circles, coin_classifications, total_value, coin_count):
    """Draw detection results on the image"""
    result_img = image.copy()
    
    # Draw detected circles and labels
    for i, (x, y, r) in enumerate(circles):
        if i < len(coin_classifications):
            coin_type, confidence = coin_classifications[i]
        else:
            coin_type, confidence = 'Unknown', 0
        
        # Get display info
        if coin_type in COIN_DATA:
            color = COIN_DATA[coin_type]['display_color']
            display_name = COIN_DATA[coin_type]['display_name']
        else:
            color = (128, 128, 128)
            display_name = 'Unknown'
        
        # Determine if confident detection
        is_confident = confidence > 50  # Lowered threshold
        
        # Draw circle
        thickness = 3 if is_confident else 2
        cv2.circle(result_img, (x, y), r, color, thickness)
        cv2.circle(result_img, (x, y), 2, color, 3)
        
        # Draw labels
        label = f"{display_name}"
        status = f"{confidence:.0f}%"
        
        cv2.putText(result_img, label, (x - r, y - r - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(result_img, status, (x - r, y - r - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Draw info panel
    overlay = result_img.copy()
    cv2.rectangle(overlay, (10, 10), (450, 200), (0, 0, 0), -1)
    result_img = cv2.addWeighted(result_img, 0.7, overlay, 0.3, 0)
    
    # Title
    cv2.putText(result_img, "INDIAN COIN DETECTOR", (15, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Total value
    cv2.putText(result_img, f"Total: Rs {total_value:.0f}", 
                (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    # Coin counts
    y_offset = 100
    for coin_type in ['Rupee_10', 'Rupee_5', 'Rupee_2', 'Rupee_1']:
        if coin_type in coin_count and coin_count[coin_type] > 0:
            display_name = COIN_DATA[coin_type]['display_name']
            count = coin_count[coin_type]
            value = COIN_DATA[coin_type]['value'] * count
            color = COIN_DATA[coin_type]['display_color']
            
            text = f"{display_name} x {count} = Rs {value}"
            cv2.putText(result_img, text, (15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            y_offset += 25
    
    # Controls
    cv2.putText(result_img, "Press 'Q' to quit", (15, result_img.shape[0] - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return result_img

def main():
    # Initialize detector
    detector = CoinDetector()
    
    if not detector.is_trained:
        print("\nERROR: Model training failed!")
        print("Cannot proceed without a trained model.")
        return
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("\n" + "="*50)
    print("INDIAN COIN DETECTOR - READY")
    print("="*50)
    print("Press 'Q' to quit")
    print("="*50 + "\n")
    
    frame_count = 0
    last_detection_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        frame_count += 1
        
        # Process detection every N frames
        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            circles = detect_coins(frame)
            
            coin_classifications = []
            total_value = 0
            coin_count = {}
            
            if len(circles) > 0:
                # Classify each detected coin
                for circle in circles:
                    x, y, r = circle
                    coin_type, confidence = detector.predict_coin(frame, x, y, r)
                    coin_classifications.append((coin_type, confidence))
                    
                    # Count only confident detections
                    if coin_type in COIN_DATA and confidence > 50:  # Lowered threshold
                        total_value += COIN_DATA[coin_type]['value']
                        coin_count[coin_type] = coin_count.get(coin_type, 0) + 1
        
        # Draw results
        if 'circles' in locals() and 'coin_classifications' in locals():
            result_frame = draw_results(frame, circles, coin_classifications, 
                                       total_value, coin_count)
        else:
            result_frame = frame.copy()
            cv2.putText(result_frame, "No coins detected", (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow('Indian Coin Detector', result_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == ord('Q'):
            print("\nShutting down...")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Program terminated.")

if __name__ == "__main__":
    main()