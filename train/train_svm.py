import cv2
import numpy as np
import os

IMG_WIDTH, IMG_HEIGHT = 64, 128

hog = cv2.HOGDescriptor(_winSize=(IMG_WIDTH, IMG_HEIGHT), #Looks at patterns of edges and shapes
                        _blockSize=(16, 16), 
                        _blockStride=(8, 8), 
                        _cellSize=(16, 16), 
                        _nbins=9)

def load_dataset():
    features_list = []
    labels_list = []
    categories = {'closed': 0, 'open': 1}
    
    for folder_name, label in categories.items():
        folder_path = os.path.join("dataset", folder_name)
        if not os.path.exists(folder_path):
            continue

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # Resize the picture so all images match exactly
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            # Turn the image into features (numbers)
            hog_features = hog.compute(img)
            features_list.append(hog_features.flatten())
            labels_list.append(label) 
    return np.array(features_list, dtype=np.float32), np.array(labels_list, dtype=np.int32)
def main():
    print("1. Reading your images and converting them to numbers...")
    X_train, y_train = load_dataset()

    if len(X_train) == 0:
        print("Error: Your dataset folders are empty! Please check your dataset path.")
        exit()

    print("2. Training the Support Vector Machine (SVM) AI model...")
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    svm.setC(0.01) 

    svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)

    # Save the trained AI model
    svm.save("door_svm_model.xml")
    print("Success! Your AI is ready and saved as 'door_svm_model.xml'.")

    _, responses = svm.predict(X_train)
    predicted_labels = responses.flatten()
    
    correct = np.sum(predicted_labels == y_train)
    total_images = len(y_train)
    
    training_accuracy = (correct / total_images) * 100
    print(training_accuracy)
    load_dataset()

if __name__=="__main__":
    main()