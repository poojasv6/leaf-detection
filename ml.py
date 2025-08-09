from keras.models import load_model  # TensorFlow is required for Keras to work
import cv2  # Install opencv-python
import numpy as np
import os

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("keras_Model.h5", compile=False)

# Load the labels
class_names = open("labels.txt", "r").readlines()

# Try different camera indices and backends to resolve camera access issues
def initialize_camera():
    """Try to initialize camera with different backends and indices"""
    camera_indices = [0, 1, 2]
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    
    for index in camera_indices:
        for backend in backends:
            try:
                camera = cv2.VideoCapture(index, backend)
                if camera.isOpened():
                    print(f"Camera initialized successfully with index {index} and backend {backend}")
                    return camera
            except:
                continue
    
    # If no camera works, try without specifying backend
    for index in camera_indices:
        camera = cv2.VideoCapture(index)
        if camera.isOpened():
            print(f"Camera initialized successfully with index {index}")
            return camera
    
    return None

# Initialize camera
camera = initialize_camera()

if camera is None:
    print("Error: Could not access any camera. Please check:")
    print("1. Camera is connected and not in use by another application")
    print("2. Camera permissions are granted")
    print("3. Try running the script as administrator")
    
    # Fallback to image file if camera fails
    print("Attempting to use test image instead...")
    if os.path.exists("test_image.jpg"):
        image = cv2.imread("test_image.jpg")
    else:
        # Create a dummy image for testing
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(image, "Camera not available", (50, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Process the image
    if image is not None and image.shape[0] > 0:
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
        cv2.imshow("Test Image", image)
        
        # Make the image a numpy array and reshape it to the models input shape
        image = np.asarray(image, dtype=np.float32).reshape(1, 224, 224, 3)
        
        # Normalize the image array
        image = (image / 127.5) - 1
        
        # Predicts the model
        prediction = model.predict(image)
        index = np.argmax(prediction)
        class_name = class_names[index]
        confidence_score = prediction[0][index]
        
        print("Class:", class_name[2:], end="")
        print("Confidence Score:", str(np.round(confidence_score * 100))[:-2], "%")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()
else:
    # Camera is available, proceed with live feed
    while True:
        # Grab the webcamera's image
        ret, image = camera.read()
        
        if not ret or image is None:
            print("Failed to capture image from camera")
            continue
            
        # Check if image is valid
        if image.shape[0] == 0 or image.shape[1] == 0:
            print("Invalid image dimensions")
            continue

        # Resize the raw image into (224-height,224-width) pixels
        try:
            image_resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
        except cv2.error as e:
            print(f"Error resizing image: {e}")
            continue

        # Show the image in a window
        cv2.imshow("Webcam Image", image_resized)

        # Make the image a numpy array and reshape it to the models input shape
        image_array = np.asarray(image_resized, dtype=np.float32).reshape(1, 224, 224, 3)

        # Normalize the image array
        image_array = (image_array / 127.5) - 1

        # Predicts the model
        prediction = model.predict(image_array)
        index = np.argmax(prediction)
        class_name = class_names[index]
        confidence_score = prediction[0][index]

        # Print prediction and confidence score
        print("Class:", class_name[2:], end="")
        print("Confidence Score:", str(np.round(confidence_score * 100))[:-2], "%")

        # Listen to the keyboard for presses
        keyboard_input = cv2.waitKey(1)

        # 27 is the ASCII for the esc key on your keyboard
        if keyboard_input == 27:
            break

    camera.release()
    cv2.destroyAllWindows()
