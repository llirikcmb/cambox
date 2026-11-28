# cambox
Turns existing RTSP cameras into zone-based alerts with 5-second clips in Telegram. Multi-stream, YOLO11 + ByteTrack, TensorRT FP16, camera-offline watchdog, 12-hour stability benchmarks.

## Scenario

The project is built against a written client brief: a small campus with a
service yard, a parking lot, a building entrance and a visitor waiting room,
four fixed RTSP cameras, and a security officer who wants one Telegram clip
per incident instead of 30 live tiles. The brief defines the zones, the rules
with their thresholds, the health alerts and the acceptance tests; real CCTV
footage from the public MEVA dataset stands in for the cameras.

Read it here: [docs/requirements.md](docs/requirements.md).


## Licensing

This project is licensed under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)). The licence is dictated by the default detector, [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; for a closed-source deployment you need either an [Ultralytics Enterprise License](https://www.ultralytics.com/license) or a detector under a permissive licence (RF-DETR, YOLOX, D-FINE are Apache-2.0) plugged into `src/cambox/detect/`. Sample footage is from the [MEVA dataset](https://mevadata.org) (CC BY 4.0). Not legal advice.