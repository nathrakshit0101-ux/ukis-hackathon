"""Insert 6 ILLUSTRATIVE demo records (same as the frontend demo set). Not real detections."""
import json, urllib.request, sys
API = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
demo = [
 (30.18,78.95,"fire","high",.93,"Uttarkashi region"),
 (29.95,79.25,"forest_change","medium",.87,"Almora region"),
 (30.35,78.75,"risk","high",.89,"Dehradun region"),
 (29.78,79.05,"recovery","low",.91,"Pauri region"),
 (30.42,79.32,"fire","high",.84,"Chamoli region"),
 (29.38,79.46,"forest_change","medium",.78,"Nainital region"),
]
for lat,lng,t,r,c,loc in demo:
    body={"latitude":lat,"longitude":lng,"detection_type":t,"risk_level":r,"confidence":c,
          "location_name":loc,"source":"DEMO SEED (illustrative)","observation":"Illustrative record for demonstration only."}
    urllib.request.urlopen(urllib.request.Request(API+"/detections",json.dumps(body).encode(),{"Content-Type":"application/json"})).read()
print("seeded", len(demo))
