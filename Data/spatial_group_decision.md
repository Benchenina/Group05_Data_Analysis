# Spatial grouping decision (Group 05)

**Evidence**
- 30 sensor IDs; each appears in 5 to 5 of the 5 zones.
- Latitude/longitude vary within every sensor over almost the whole study area.
- Zones contain all sensors and their coordinate boxes overlap.

**Decision.** A reliable *spatial* GroupKFold is **not** possible: neither `sensor_node_id` nor `field_zone`
identifies a stable physical unit. GroupKFold by each is still run because workflow Step 11.1 asks for it,
but it is reported only as an **unseen-ID / unseen-label diagnostic**, never as unseen-location generalisation.
