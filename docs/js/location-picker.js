// Google Maps place selection for the Search Lab.
//
// Without an API key this uses Google's embeddable place map and accepts a
// place name/address.  If a site owner sets globalThis.AIAL_GOOGLE_MAPS_API_KEY,
// the same control also loads the interactive Maps JavaScript API, allowing a
// click on the map.  No key is embedded in this repository.

const DEFAULT_CENTER = { lat: 6.5244, lng: 3.3792 }; // Lagos, Nigeria
let mapsPromise = null;

export function googleMapsKey() {
  return String(globalThis.AIAL_GOOGLE_MAPS_API_KEY ?? "").trim();
}

export function googleEmbedUrl(place) {
  return `https://www.google.com/maps?q=${encodeURIComponent(place)}&z=15&output=embed`;
}

/** Load the optional interactive Maps JavaScript API once. */
export function loadGoogleMaps() {
  if (globalThis.google?.maps) return Promise.resolve(globalThis.google.maps);
  const key = googleMapsKey();
  if (!key) return Promise.reject(new Error("No Google Maps API key is configured."));
  if (mapsPromise) return mapsPromise;

  mapsPromise = new Promise((resolve, reject) => {
    const callbackName = `__aialGoogleMapsReady${Date.now()}`;
    let timeout;
    const cleanup = () => {
      clearTimeout(timeout);
      delete globalThis[callbackName];
    };
    globalThis[callbackName] = () => {
      cleanup();
      if (globalThis.google?.maps) resolve(globalThis.google.maps);
      else {
        mapsPromise = null;
        reject(new Error("Google Maps did not initialize."));
      }
    };
    const script = document.createElement("script");
    script.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(key)}&callback=${callbackName}`;
    script.async = true;
    script.defer = true;
    script.onerror = () => {
      cleanup();
      mapsPromise = null;
      reject(new Error("Google Maps could not be loaded. Check the API key and your connection."));
    };
    timeout = setTimeout(() => {
      cleanup();
      mapsPromise = null;
      reject(new Error("Google Maps took too long to load."));
    }, 15000);
    document.head.appendChild(script);
  });
  return mapsPromise;
}

function geocode(geocoder, request) {
  return new Promise((resolve, reject) => {
    geocoder.geocode(request, (results, status) => {
      if (status === "OK" && results?.length) resolve(results);
      else reject(new Error(`Google Maps could not find that place (${status}).`));
    });
  });
}

/**
 * Wire the Google Maps controls.
 *
 * onPick receives { name, lat, lng, source }.  lat/lng are null for the
 * no-key embedded-place fallback.  The caller decides how to add the place to
 * its teaching graph.
 */
export function setupGooglePicker({
  iframe,
  interactive,
  placeInput,
  roleSelect,
  button,
  note,
  onPick,
}) {
  let map = null;
  let marker = null;
  let geocoder = null;
  let maps = null;
  let clickBound = false;
  let busy = false;

  const showEmbed = (place) => {
    iframe.src = googleEmbedUrl(place);
    iframe.hidden = false;
    interactive.hidden = true;
  };

  const usePick = async (pick, message) => {
    try {
      await onPick(pick);
      note.textContent = message;
    } catch (error) {
      note.textContent = `Could not use that location: ${error.message}`;
    }
  };

  const setMarker = (location) => {
    if (!maps || !map) return;
    if (marker) marker.setPosition(location);
    else marker = new maps.Marker({ map, position: location });
  };

  const bindMapClick = () => {
    if (clickBound || !map || !geocoder) return;
    clickBound = true;
    map.addListener("click", async (event) => {
      const lat = event.latLng.lat();
      const lng = event.latLng.lng();
      let name = `${lat.toFixed(5)}, ${lng.toFixed(5)}`;
      setMarker(event.latLng);
      try {
        const results = await geocode(geocoder, { location: event.latLng });
        if (results[0]?.formatted_address) name = results[0].formatted_address;
      } catch {
        // Coordinates are still a valid location name if reverse geocoding is
        // unavailable or the key does not have that service enabled.
      }
      await usePick(
        { name, lat, lng, source: "google-click", role: roleSelect.value },
        `Picked ${name}. It was added to the search graph with estimated connections.`
      );
    });
  };

  button.addEventListener("click", async () => {
    if (busy) return;
    const place = placeInput.value.trim();
    if (!place) {
      note.textContent = "Enter a place or address first, for example Lagos State University.";
      placeInput.focus();
      return;
    }
    busy = true;
    button.disabled = true;
    try {
      if (!googleMapsKey()) {
        // The embed is a place search/visual picker, not a cross-origin click
        // handler.  Keep the no-key workflow useful without pretending that it
        // provides interactive map events.
        showEmbed(place);
        await usePick(
          { name: place, lat: null, lng: null, source: "embed", role: roleSelect.value },
          `Using “${place}” from Google Maps place search. Connection costs are estimates for this search demo.`
        );
        return;
      }

      try {
        maps = await loadGoogleMaps();
      } catch (error) {
        // A key is optional.  Fall back to the embed and the place name rather
        // than leaving the lab unable to pick a location.
        showEmbed(place);
        await usePick(
          { name: place, lat: null, lng: null, source: "embed-fallback", role: roleSelect.value },
          `${error.message} Using the place name with the embedded map instead.`
        );
        return;
      }

      interactive.hidden = false;
      iframe.hidden = true;
      if (!map) {
        map = new maps.Map(interactive, { center: DEFAULT_CENTER, zoom: 13 });
        geocoder = new maps.Geocoder();
        bindMapClick();
      }
      try {
        const results = await geocode(geocoder, { address: place });
        const result = results[0];
        const location = result.geometry.location;
        map.setCenter(location);
        map.setZoom(15);
        setMarker(location);
        await usePick(
          {
            name: result.formatted_address || place,
            lat: location.lat(),
            lng: location.lng(),
            source: "google-search",
            role: roleSelect.value,
          },
          `Picked ${result.formatted_address || place}. Search for another place or click the map to change it.`
        );
      } catch (error) {
        note.textContent = `${error.message} You can click the map to pick a location instead.`;
      }
    } finally {
      busy = false;
      button.disabled = false;
    }
  });

  note.textContent = googleMapsKey()
    ? "Interactive Google Maps is enabled. Search for a place or click the map to pick a location."
    : "No API key is configured. Enter a place or address; Google Maps will show it in the embedded map and the lab will use that place name. Click-to-pick needs an API key.";
}
