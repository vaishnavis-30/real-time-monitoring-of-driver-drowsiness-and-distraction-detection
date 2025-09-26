import cv2
import numpy as np
import os

# Path to dataset folder containing fingerprint images
DATASET_PATH =  r"C:\Users\sarxx\Downloads\Altered-Easy"
# Load ORB detector
orb = cv2.ORB_create(nfeatures=500)

# Function to extract ORB features from an image
def extract_features(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None, None
    keypoints, descriptors = orb.detectAndCompute(image, None)
    return keypoints, descriptors

# Load dataset and store descriptors
def load_dataset(dataset_path):
    dataset_descriptors = []
    image_paths = []
    
    for file in os.listdir(dataset_path):
        img_path = os.path.join(dataset_path, file)
        _, descriptors = extract_features(img_path)
        if descriptors is not None:
            dataset_descriptors.append(descriptors)
            image_paths.append(img_path)
    
    return dataset_descriptors, image_paths

# Match fingerprints using FLANN-based matcher
def match_fingerprints(query_descriptors, dataset_descriptors, image_paths, k=2):
    if query_descriptors is None:
        return None, None

    # FLANN-based matcher parameters
    FLANN_INDEX_LSH = 6
    index_params = dict(algorithm=FLANN_INDEX_LSH, table_number=6, key_size=12, multi_probe_level=1)
    search_params = dict(checks=50)

    flann = cv2.FlannBasedMatcher(index_params, search_params)

    best_match = None
    best_score = 0
    best_image = None

    for i, descriptors in enumerate(dataset_descriptors):
        if descriptors is None:
            continue
        matches = flann.knnMatch(query_descriptors, descriptors, k=2)

        # ✅ Fix: Check if there are at least two matches
        good_matches = [m for match in matches if len(match) == 2 for m, n in [match] if m.distance < 0.75 * n.distance]

        if len(good_matches) > best_score:
            best_score = len(good_matches)
            best_match = matches
            best_image = image_paths[i]

    return best_image, best_score


def main():
    # Load the dataset
    dataset_descriptors, image_paths = load_dataset(DATASET_PATH)

    # Path to the fingerprint to match
    query_image_path = r"C:\Users\sarxx\Downloads\Altered-Easy\100__M_Left_index_finger_Zcut.BMP"
    _, query_descriptors = extract_features(query_image_path)

    # Match fingerprint
    best_match, score = match_fingerprints(query_descriptors, dataset_descriptors, image_paths)

    if best_match:
        print(f"Best match found: {best_match} with {score} good matches")
        # Display images
        query_image = cv2.imread(query_image_path)
        match_image = cv2.imread(best_match)

        cv2.imshow("Query Fingerprint", query_image)
        cv2.imshow("Matched Fingerprint", match_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No match found!")

if __name__ == "__main__":
    main()
