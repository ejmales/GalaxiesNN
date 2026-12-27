# Small Neural Network for classifying Galaxy Shapes

A small neural network with 1 hidden layer and 32 hidden neurons, trained using 150 100x100 pixel images, to classify galaxies by shape; Elliptical, Irregular, Lenticular, or Spiral. Currently has a ~55% accuracy rate on 49 test images.

<table>
  <tr>
    <td align="center">
      <img src="images\Figure_1.png" width="400"><br>
      <em>Example of wrongly classified galaxy</em>
    </td>
    <td align="center">
      <img src="images\Figure_2.png" width="400"><br>
      <em>Example of wrongly classified galaxy</em>
    </td>
    <td align="center">
      <img src="images\Figure_3.png" width="400"><br>
      <em>Example of wrongly classified galaxy</em>
    </td>
  </tr>
</table>

## What it does

- galaxies.py is a set of coordinates for 50 of each shape galaxy, along with their names. Created by Claude
- makegalaxydata.py reads galaxy.py and gets the fits file for each set of coordinates, and saves it under its name
- galaxyclassification.py uses these fits files to train the neural network and then test it, outputting the result of the tests and its accuracy rate, along with images of any galaxies it classified incorrectly.

## Why

JWST and other telescopes observe the same object in many wavelength filters, and each filter shows different physics: infrared light passes through dust that blocks visible light, while blue light highlights hot young stars. Seeing the filters side by side makes that difference visible, rather than just something described in a textbook.

## Libraries

- NumPy
- Matplotlib
- Pandas
- Astropy
- pathlib
- Astroquery

## Limitations and ideas for future work

- Only a ~55% accuracy rate. Train on more data with higher resolution?

## Acknowledgements

Images from the Digitized Sky Survey, retrieved from the ESO archive.
