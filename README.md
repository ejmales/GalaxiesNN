# Small Neural Network for classifying Galaxy Shapes

A small neural network written in NumPy, without ML libraries, with 1 hidden layer and 32 hidden neurons, trained using 150 100x100 pixel images, to classify galaxies by shape; Elliptical, Irregular, Lenticular, or Spiral. Currently has a ~55% accuracy on 49 test images, where random guessing would give about 25%.

 ## Examples of wrongly classified galaxies
<table>
  <tr>
    <td align="center">
      <img src="images/Figure_3.png" width="400"><br>
      <em>Guessed elliptical, actual lenticular</em>
    </td>
    <td align="center">
      <img src="images/Figure_7.png" width="400"><br> 
      <em>Guessed lenticular, actual spiral</em>
    </td>
    <td align="center">
      <img src="images/Figure_5.png" width="400"><br>
      <em>Guessed elliptical, actual irregular</em>
    </td>
  </tr>
</table>

## What it does

- galaxies.py is a set of coordinates for 50 of each shape galaxy, along with their names. Created by Claude
- makegalaxydata.py reads galaxy.py and gets the fits file for each set of coordinates, and saves it under its name
- galaxyclassification.py uses these fits files to train the neural network and then test it, outputting the result of the tests and its accuracy rate, along with images of any galaxies it classified incorrectly.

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

Digitized Sky Survey images, retrieved through NASA's SkyView. Galaxy coordinates and classifications from OpenNGC (CC-BY-SA-4.0).
