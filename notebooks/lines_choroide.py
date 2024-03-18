import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as p


def m(centroid_1, centroid_2):
    y = centroid_2[1] - centroid_1[1]
    x = centroid_2[0] - centroid_1[0]
    m = y / x
    return m


def line_equation(x, centroid_1, centroid_2):
    c = m(centroid_1, centroid_2)
    n = centroid_1[1] - (c * centroid_1[0])
    return c * x + n


def generate_lines(
    start: list,
    finish: list,
    img: np.ndarray,
    z: int,
    angle: int = 5,
    max_angle: int = 360,
):
    _angle = np.arctan2(finish[1] - start[1], finish[0] - start[0])
    endpoints = []

    for i in range(angle, max_angle, angle):
        # Calculate new endpoint based on angle
        x_end = int(start[0] + (np.cos(np.radians(i) + _angle)) * 10)
        y_end = int(start[1] + (np.sin(np.radians(i) + _angle)) * 10)

        # Generate points along the line
        for x in range(1, 30, 10):
            point = (
                int(start[0] + x),
                int(line_equation(start[0] + x, start, (x_end, y_end))),
                z,
            )
            try:
                if (
                    0 <= point[0] < img.shape[0]
                    and 0 <= point[1] < img.shape[1]
                    and 0 <= point[2] < img.shape[2]
                ):
                    if img[point[0], point[1], point[2]] <= 60:
                        print(point)
                        endpoints.append(point)
            except Exception as e:
                print(e)

    return endpoints


if __name__ == "__main__":
    img = nib.load("/home/andre/Downloads/orig_nu.nii.gz").get_fdata()

    start = [157.6049180327871, 142.4692967302453, 119]
    finish = [152.4049180327874, 140.08089578195984, 119]
    final_points = generate_lines(
        start, finish, img, z=119, angle=10, max_angle=360
    )
    plt.imshow(img[:, :, 119].T, cmap="gray")
    plt.plot(
        [int(start[0]), int(finish[0])],
        [int(start[1]), int(finish[1])],
        color="green",
    )
    # for point in final_points:
    #     # plot here the line that takes the start point x and y (indices 0 and 1)
    #     # and gets the correspondent on the point to plot a line from the start
    #     # to the point values position
    #     plt.plot(
    #         [int(start[0]), point[0]], [int(start[1]), point[1]], color="red"
    #     )
    plt.show()
