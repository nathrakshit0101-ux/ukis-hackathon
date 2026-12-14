
import requests
import xml.etree.ElementTree as ET
import pystac_client
import planetary_computer

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

scene_ids = [
    "S2A_MSIL2A_20261022T053241_R105_T43RGN_20261022T102211",
    "S2C_MSIL2A_20261129T053201_R105_T43RGN_20261129T084005"
]

keywords = [
    "QUANTIFICATION_VALUE",
    "BOA_ADD_OFFSET",
    "BOA_QUANTIFICATION_VALUE"
]

for scene_id in scene_ids:
    print("\n" + "=" * 65)
    print("SCENE:", scene_id)
    print("=" * 65)

    items = list(catalog.search(
        collections=["sentinel-2-l2a"],
        ids=[scene_id]
    ).items())

    if not items:
        print("Scene not found.")
        continue

    item = planetary_computer.sign(items[0])
    metadata_url = item.assets["product-metadata"].href

    print("\nDownloading product metadata...")

    response = requests.get(metadata_url, timeout=60)
    response.raise_for_status()

    root = ET.fromstring(response.content)

    found = False

    for element in root.iter():
        tag = element.tag.split("}")[-1]

        if any(keyword in tag for keyword in keywords):
            found = True
            print(
                f"\n{tag}:",
                element.text.strip() if element.text else None
            )

            if element.attrib:
                print("Attributes:", element.attrib)

    if not found:
        print("No matching calibration fields found.")

    print("\nMetadata inspection completed.")
