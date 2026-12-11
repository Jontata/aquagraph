Run off functions --> https://en.wikipedia.org/wiki/Runoff_curve_number
Land cover

## Soil types: JB2014

- [Official soil-map metadata](https://geodata-info.dk/srv/dan/catalog.search#/metadata/da22d09d-eec3-44f6-a470-c551e03d512b).
- [Download soil polygons around Stovring as GeoJSON](https://geodata.fvm.dk/geoserver/Jordbunds_og_terraenforhold/wfs?service=WFS&version=2.0.0&request=GetFeature&typeNames=Jordbunds_og_terraenforhold%3AJordbundskort_2014&srsName=EPSG%3A25832&bbox=545000%2C6299000%2C556000%2C6311000%2CEPSG%3A25832&outputFormat=application%2Fjson).
- Save the unmodified response as [stovring_soil_JB2014.geojson](data/land_surface/stovring_soil_JB2014.geojson). It includes `JB_nr` and `Jordtype`.
- Query bounds: west 545000, south 6299000, east 556000, north 6311000 in EPSG:25832. Intersecting polygons can extend beyond these bounds.

Generate the preview using the existing temporary plotting environment:

```sh
MPLCONFIGDIR=tmp/.mplconfig tmp/.venv/bin/python tmp/visualize_soil.py
```

The [plot](tmp/soil_JB2014.png) uses a 10 m display grid only; it does not change the downloaded polygons or imply 10 m survey accuracy. The WFS is a live service, so retain the downloaded response to preserve this snapshot.
