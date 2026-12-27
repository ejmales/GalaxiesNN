from astroquery.skyview import SkyView
import astropy.units as u
from astropy.utils.data import conf
conf.remote_timeout = 60
from galaxies import galaxies
from pathlib import Path
from astropy.coordinates import SkyCoord
import time

for label, objects in galaxies.items():
    folder = Path("galaxy_data") / label
    folder.mkdir(parents=True, exist_ok=True)
    
    for name, coords in objects.items():
        path = folder / f"{name}.fits"
        if path.exists():
            continue                   
        for survey in ["DSS2 Red", "DSS1 Red", "DSS"]:
            try:
                position = SkyCoord(coords, frame="icrs")
                images = SkyView.get_images(position=position, survey=[survey],
                                radius=5 * u.arcmin, pixels=100)
                if images:
                    images[0].writeto(path)
                    print("saved", path, "from", survey)
                    break
                else:
                    print("no image for", name)
            except Exception as e:
                print("failed", name, e)

        time.sleep(1) 