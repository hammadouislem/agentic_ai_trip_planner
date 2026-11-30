import { CircleMarker, MapContainer, Polyline, Popup, TileLayer, useMap } from 'react-leaflet'
import { useEffect } from 'react'
import { DAY_COLORS } from './DayPlan'

function FitBounds({ points }) {
  const map = useMap()
  useEffect(() => {
    if (points.length === 1) map.setView(points[0], 13)
    else if (points.length > 1) map.fitBounds(points, { padding: [30, 30] })
  }, [map, JSON.stringify(points)]) // eslint-disable-line react-hooks/exhaustive-deps
  return null
}

export default function TripMap({ days }) {
  const located = days.map((d) => ({ ...d, stops: d.stops.filter((s) => s.lat != null && s.lon != null) }))
  const points = located.flatMap((d) => d.stops.map((s) => [s.lat, s.lon]))
  if (!points.length) return <div className="map empty-map">No coordinates for these places.</div>

  return (
    <div className="map">
      <MapContainer center={points[0]} zoom={12} scrollWheelZoom={false} style={{ height: '100%', width: '100%' }}>
        <TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
        {located.map((d) => {
          const color = DAY_COLORS[(d.day - 1) % DAY_COLORS.length]
          return [
            <Polyline key={`l${d.day}`} positions={d.stops.map((s) => [s.lat, s.lon])} pathOptions={{ color, weight: 3, dashArray: '6 6' }} />,
            ...d.stops.map((s, i) => (
              <CircleMarker key={`${d.day}-${s.id}`} center={[s.lat, s.lon]} radius={9}
                pathOptions={{ color: '#fff', weight: 2, fillColor: color, fillOpacity: 1 }}>
                <Popup><b>Day {d.day} · stop {i + 1}</b><br />{s.start} — {s.name}</Popup>
              </CircleMarker>
            )),
          ]
        })}
        <FitBounds points={points} />
      </MapContainer>
      <div className="legend">
        {located.map((d) => <span key={d.day}><i style={{ background: DAY_COLORS[(d.day - 1) % DAY_COLORS.length] }} />Day {d.day}</span>)}
      </div>
    </div>
  )
}
