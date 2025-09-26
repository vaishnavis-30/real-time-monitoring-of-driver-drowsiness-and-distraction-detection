import cv2
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import os

# Step 1: Load and preprocess fingerprint images
def load_fingerprint_images(dataset_path):
    images = []
    labels = []
    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)
        if os.path.isdir(label_path):
            for image_file in os.listdir(label_path):
                image_path = os.path.join(label_path, image_file)
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    images.append(image)
                    labels.append(label)
                else:
                    print(f"Failed to load image: {image_path}")
    return images, labels

# Step 2: Extract features (e.g., minutiae points or SIFT features)
def extract_features(images):
    sift = cv2.SIFT_create()
    descriptors_list = []
    for image in images:
        _, descriptors = sift.detectAndCompute(image, None)
        if descriptors is not None:
            descriptors_list.append(descriptors)
    return descriptors_list

# Step 3: Match fingerprints using a nearest neighbor approach
def match_fingerprints(query_descriptors, dataset_descriptors, labels, k=5):
    # Flatten descriptors for matching
    query_features = np.vstack(query_descriptors)
    dataset_features = np.vstack([desc for desc in dataset_descriptors if desc is not None])

    # Standardize features
    scaler = StandardScaler()
    dataset_features = scaler.fit_transform(dataset_features)
    query_features = scaler.transform(query_features)

    # Use k-Nearest Neighbors for matching
    nn = NearestNeighbors(n_neighbors=k, metric='euclidean')
    nn.fit(dataset_features)
    distances, indices = nn.kneighbors(query_features)

    # Map indices to labels
    matched_labels = [labels[idx] for idx in indices.flatten()]
    return matched_labels, distances

# Main function
def main():
    # Update these paths with the actual paths on your system
    dataset_path = r"C:\Users\sarxx\Downloads\archive (1)\SOCOFing\Altered\Altered-Easy"  # Replace with your dataset path
    query_image_path = r"C:\Users\sarxx\Downloads\archive (1)\SOCOFing\Altered\Altered-Easy\100__M_Left_little_finger_CR.BMP"  # Replace with your query image path

    # Verify paths
    if not os.path.exists(dataset_path):
        print(f"Dataset path does not exist: {dataset_path}")
        return
    if not os.path.exists(query_image_path):
        print(f"Query image path does not exist: {query_image_path}")
        return

    # Load dataset
    images, labels = load_fingerprint_images(dataset_path)

    # Extract features from dataset
    dataset_descriptors = extract_features(images)

    # Load and extract features from query image
    query_image = cv2.imread(query_image_path, cv2.IMREAD_GRAYSCALE)
    if query_image is None:
        print(f"Failed to load query image: {query_image_path}")
        return
    query_descriptors = extract_features([query_image])

    # Match fingerprints
    matched_labels, distances = match_fingerprints(query_descriptors, dataset_descriptors, labels)

    # Display results
    print("Matched Labels:", matched_labels)
    print("Distances:", distances)

if __name__ == "__main__":
    main()