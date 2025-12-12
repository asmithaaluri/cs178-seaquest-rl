import cv2
import numpy as np
import matplotlib.pyplot as plt

def create_template(example_image_path):
    # load the image from given path
    img = cv2.imread(example_image_path)

    # convert the image to grayscale
    template = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return template


def preprocess(img):
    #convert to grayscale and blur it
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    return gray



def count_objects_in_lower_frame(obs, template, threshold=0.45, debug=False):
    #counts how many times a template appears in the lower quarter of the observation.
    
    #make sure the obs is in grayscale
    gray_obs = preprocess(obs)
    #get weight and height
    h, w = gray_obs.shape

    # extact the diver bar
    lower_frame = gray_obs[175:190, :]

    template = cv2.GaussianBlur(template, (3,3), 0)

    #template matching
    res = cv2.matchTemplate(lower_frame, template, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= threshold)
    pts = list(zip(*loc[::-1]))

    #non-max suppression
    filtered = []
    min_dist = max(template.shape) // 2

    for pt in pts:
        if all(np.linalg.norm(np.array(pt) - np.array(f)) > min_dist for f in filtered):
            filtered.append(pt)

    # debug
    if debug and len(filtered) > 0:
        show = cv2.cvtColor(lower_frame, cv2.COLOR_GRAY2RGB)
        th, tw = template.shape[:2]
        for (x, y) in filtered:
            cv2.rectangle(show, (x, y), (x+tw, y+th), (255,0,0), 1)
        plt.figure(figsize=(3,2))
        plt.imshow(show)
        plt.title(f"Matches: {len(filtered)}")
        plt.axis("off")
        plt.show()

    return len(filtered)