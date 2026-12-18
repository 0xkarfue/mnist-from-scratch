import numpy as np
import struct  # to read binary data
from array import array  # python list with single datatype


class MnistDataloader:

    def __init__(
        self,
        training_images_filepath,
        training_labels_filepath,
        test_images_filepath,
        test_labels_filepath,
    ):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath

    def read_images_labels(self, images_filepath, labels_filepath):

        # Read labels
        with open(labels_filepath, "rb") as file:
            magic, label_count = struct.unpack(">II", file.read(8))

            if magic != 2049:
                raise ValueError("Invalid label file")

            labels = np.frombuffer(file.read(), dtype=np.uint8)

        # Read images
        with open(images_filepath, "rb") as file:
            magic, image_count, rows, cols = struct.unpack(
                ">IIII", file.read(16)
            )

            if magic != 2051:
                raise ValueError("Invalid image file")

            images = np.frombuffer(file.read(), dtype=np.uint8)

        # Validate the data
        if len(labels) != label_count:
            raise ValueError("Label count mismatch")

        if len(labels) != image_count:
            raise ValueError("Image and label counts do not match")

        if images.size != image_count * rows * cols:
            raise ValueError("Image data size mismatch")

        # Organize pixels into individual images
        images = images.reshape(image_count, rows, cols)

        return images, labels

    def load_data(self):

        x_train, y_train = self.read_images_labels(
            self.training_images_filepath,
            self.training_labels_filepath,
        )

        x_test, y_test = self.read_images_labels(
            self.test_images_filepath,
            self.test_labels_filepath,
        )

        return (x_train, y_train), (x_test, y_test)
