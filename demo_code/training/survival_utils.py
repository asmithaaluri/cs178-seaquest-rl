import cv2
from matplotlib import pyplot as plt
import numpy as np

def find_oxygen_percentage(obs,debug=False):
    """
    find amount of oxygen in the oxygen bar
    """
    #convert the obs to grayscale
    gray_obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)

    h, w = gray_obs.shape

    #get the oxygen bar
    crop = gray_obs[170:175,49:112]
    #get one row of cropped region
    pixels = crop[0]
    #get total number of pixels in a row
    total_bar = len(pixels)
    #oxygen pixels are pixels with value of 214
    oxygen = np.count_nonzero(pixels[pixels==214])


    if debug:
        plt.figure(figsize=(3,2))
        plt.imshow(crop, cmap='gray')
        plt.axis("off")
        plt.title(" Bar Extracted (170:175, 49:112)")
        plt.show()

        plt.figure(figsize=(2,2))
        plt.imshow(gray_obs, cmap='gray')
        plt.axis("off")
        plt.title("gray_obs")
        plt.show()
        print(pixels)
        print(oxygen/total_bar)

    return oxygen/total_bar