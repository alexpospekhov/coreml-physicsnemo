# FourCastNet external client

This macOS 15 client selects an exact model, task, source checkpoint, tensor signature and backend. Place both files from `Fixtures/FourCastNetCatalog` beside the corrected `FourCastNet-v1-fullband.mlpackage`. The catalog pins every package member and the physical-channel metadata.

The caller supplies a little-endian FP32 field in channel-major order, with the 26 variables in `channels.json`, then 720 latitudes from north to south and 1,440 longitudes. Supply each variable in its recorded physical units. The output is one six-hour forecast field in the chosen variable's units.

Invoke the ForecastClient executable from the package with the following arguments:

```sh
ForecastClient "$release/catalog.json" "$catalog_sha256" "$cache" input.f32 t2m forecast.f32
```

A second process can replay the calculation with the local release files and compiled cache. The SDK verifies the package before loading the cached model. For input ERA5 2018-01-01 00Z, the t2m output is valid at 06Z in kelvin. The measured interpreter run is recorded in Docs/Compatibility/FORECAST_SDK.json.

The linked release executable was also run against the staged HF dataset candidate. From the repository root, run `python Tools/check_forecast_client.py PATH_TO_ForecastClient DATASET/weights/fourcastnet WEATHER_DIR receipt.json`, where WEATHER_DIR contains the pinned ERA5 initialization, verification analysis and PyTorch forecast from the FourCastNet comparison. The verifier runs two separate client processes with network access denied, starts with an empty private compilation cache, checks cache reuse and compares the 06Z output with ERA5 and PyTorch using cosine latitude weights. [Linked-client receipt](../../Docs/Compatibility/FORECAST_LINKED_CLIENT.json)
