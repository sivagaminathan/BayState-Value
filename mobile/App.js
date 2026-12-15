import React, { useState } from "react";
import {
  ActivityIndicator,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from "react-native";
import { StatusBar } from "expo-status-bar";

// Live Render cloud deployment URL
const API_BASE_URL = "https://baystate-value.onrender.com";

const PROPERTY_TYPES = ["Single Family", "Condo", "Townhouse", "Multi-Family"];

export default function App() {
  const [town, setTown] = useState("Cambridge");
  const [zipCode, setZipCode] = useState("02139");
  const [propertyType, setPropertyType] = useState("Condo");
  const [rooms, setRooms] = useState("5");
  const [stories, setStories] = useState("1.0");
  const [livingSqft, setLivingSqft] = useState("1250");
  const [lotSqft, setLotSqft] = useState("0");
  const [yearBuilt, setYearBuilt] = useState("2015");
  const [askingPrice, setAskingPrice] = useState("1050000");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          town: town.trim(),
          zip_code: zipCode.trim(),
          property_type: propertyType,
          rooms: parseInt(rooms, 10) || 5,
          stories: parseFloat(stories) || 1.0,
          living_sqft: parseInt(livingSqft, 10) || 1000,
          lot_sqft: parseFloat(lotSqft) || 0.0,
          year_built: parseInt(yearBuilt, 10) || 1990,
          asking_price: parseFloat(askingPrice) || 500000,
        }),
      });

      if (!response.ok) {
        const errBody = await response.text();
        throw new Error(`API Error (${response.status}): ${errBody}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to connect to BayState Value API");
    } finally {
      setLoading(false);
    }
  };

  const getBadgeStyle = (verdict) => {
    if (verdict === "Underpriced Deal") return styles.badgeDeal;
    if (verdict === "Overpriced") return styles.badgeOverpriced;
    return styles.badgeFair;
  };

  const formatCurrency = (val) =>
    "$" + Number(val).toLocaleString("en-US", { maximumFractionDigits: 0 });

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.scroll}>
        <Text style={styles.title}>BayState Value</Text>
        <Text style={styles.subtitle}>
          Greater Boston Real Estate Valuation & Deal Finder
        </Text>

        <View style={styles.card}>
          <Text style={styles.label}>Town / City</Text>
          <TextInput style={styles.input} value={town} onChangeText={setTown} />

          <Text style={styles.label}>ZIP Code</Text>
          <TextInput
            style={styles.input}
            value={zipCode}
            onChangeText={setZipCode}
            keyboardType="number-pad"
          />

          <Text style={styles.label}>Property Type</Text>
          <View style={styles.chipRow}>
            {PROPERTY_TYPES.map((type) => (
              <TouchableOpacity
                key={type}
                style={[
                  styles.chip,
                  propertyType === type && styles.chipSelected,
                ]}
                onPress={() => setPropertyType(type)}
              >
                <Text
                  style={[
                    styles.chipText,
                    propertyType === type && styles.chipTextSelected,
                  ]}
                >
                  {type}
                </Text>
              </TouchableOpacity>
            ))}
          </View>

          <View style={styles.row}>
            <View style={styles.half}>
              <Text style={styles.label}>Total Rooms</Text>
              <TextInput
                style={styles.input}
                value={rooms}
                onChangeText={setRooms}
                keyboardType="number-pad"
              />
            </View>
            <View style={styles.half}>
              <Text style={styles.label}>Stories</Text>
              <TextInput
                style={styles.input}
                value={stories}
                onChangeText={setStories}
                keyboardType="decimal-pad"
              />
            </View>
          </View>

          <View style={styles.row}>
            <View style={styles.half}>
              <Text style={styles.label}>Living SqFt</Text>
              <TextInput
                style={styles.input}
                value={livingSqft}
                onChangeText={setLivingSqft}
                keyboardType="number-pad"
              />
            </View>
            <View style={styles.half}>
              <Text style={styles.label}>Lot SqFt</Text>
              <TextInput
                style={styles.input}
                value={lotSqft}
                onChangeText={setLotSqft}
                keyboardType="number-pad"
              />
            </View>
          </View>

          <View style={styles.row}>
            <View style={styles.half}>
              <Text style={styles.label}>Year Built</Text>
              <TextInput
                style={styles.input}
                value={yearBuilt}
                onChangeText={setYearBuilt}
                keyboardType="number-pad"
              />
            </View>
            <View style={styles.half}>
              <Text style={styles.label}>Asking Price ($)</Text>
              <TextInput
                style={styles.input}
                value={askingPrice}
                onChangeText={setAskingPrice}
                keyboardType="number-pad"
              />
            </View>
          </View>

          <TouchableOpacity
            style={styles.button}
            onPress={handlePredict}
            disabled={loading}
          >
            {loading ? (
              <ActivityIndicator color="#fff" />
            ) : (
              <Text style={styles.buttonText}>Evaluate Property</Text>
            )}
          </TouchableOpacity>
        </View>

        {error && (
          <View style={styles.errorBox}>
            <Text style={styles.errorText}>{error}</Text>
          </View>
        )}

        {result && (
          <View style={styles.resultCard}>
            <View style={[styles.badge, getBadgeStyle(result.verdict)]}>
              <Text style={styles.badgeText}>{result.verdict}</Text>
            </View>

            <Text style={styles.resultLabel}>Predicted Fair Value</Text>
            <Text style={styles.resultValue}>
              {formatCurrency(result.predicted_price)}
            </Text>

            <View style={styles.divider} />

            <View style={styles.row}>
              <View style={styles.half}>
                <Text style={styles.resultLabel}>Asking Price</Text>
                <Text style={styles.resultSubValue}>
                  {formatCurrency(result.asking_price)}
                </Text>
              </View>
              <View style={styles.half}>
                <Text style={styles.resultLabel}>Price Delta</Text>
                <Text style={styles.resultSubValue}>
                  {result.price_delta >= 0 ? "+" : ""}
                  {formatCurrency(result.price_delta)} ({result.delta_pct >= 0 ? "+" : ""}
                  {result.delta_pct}%)
                </Text>
              </View>
            </View>

            {result.comp_median && (
              <>
                <View style={styles.divider} />
                <Text style={styles.resultLabel}>Comps Range (25th - 75th Pct)</Text>
                <Text style={styles.resultSubValue}>
                  {formatCurrency(result.comp_low)} - {formatCurrency(result.comp_high)} (Median{" "}
                  {formatCurrency(result.comp_median)})
                </Text>
              </>
            )}

            {result.comps && result.comps.length > 0 && (
              <>
                <View style={styles.divider} />
                <Text style={styles.compsHeading}>Top {result.comps.length} Comparable Sales</Text>
                {result.comps.map((comp, idx) => (
                  <View key={`${comp.address}-${idx}`} style={styles.compCard}>
                    <Text style={styles.compAddress}>{comp.address}</Text>
                    <Text style={styles.compMeta}>
                      {comp.town} ({comp.zip_code}) • Sold {comp.sale_date}
                    </Text>
                    <Text style={styles.compPrice}>
                      {formatCurrency(comp.sale_price)} • {comp.living_sqft} sqft • Built{" "}
                      {comp.year_built} (${Math.round(comp.price_per_sqft)}/sqft)
                    </Text>
                  </View>
                ))}
              </>
            )}
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#f8fafc" },
  scroll: { padding: 20, paddingBottom: 40 },
  title: { fontSize: 28, fontWeight: "800", color: "#0f172a" },
  subtitle: { fontSize: 14, color: "#64748b", marginBottom: 16 },
  card: {
    backgroundColor: "#fff",
    borderRadius: 12,
    padding: 16,
    shadowColor: "#000",
    shadowOpacity: 0.05,
    shadowRadius: 8,
    elevation: 2,
  },
  label: { fontSize: 13, fontWeight: "600", color: "#334155", marginTop: 10 },
  input: {
    borderWidth: 1,
    borderColor: "#cbd5e1",
    borderRadius: 8,
    padding: 10,
    marginTop: 4,
    fontSize: 15,
    color: "#0f172a",
  },
  row: { flexDirection: "row", justifyContent: "space-between", gap: 12 },
  half: { flex: 1 },
  chipRow: { flexDirection: "row", flexWrap: "wrap", gap: 8, marginTop: 6 },
  chip: {
    paddingVertical: 6,
    paddingHorizontal: 12,
    borderRadius: 16,
    backgroundColor: "#e2e8f0",
  },
  chipSelected: { backgroundColor: "#0f172a" },
  chipText: { fontSize: 13, color: "#334155" },
  chipTextSelected: { color: "#fff", fontWeight: "600" },
  button: {
    backgroundColor: "#2563eb",
    borderRadius: 10,
    padding: 14,
    alignItems: "center",
    marginTop: 20,
  },
  buttonText: { color: "#fff", fontSize: 16, fontWeight: "700" },
  errorBox: {
    marginTop: 16,
    padding: 12,
    borderRadius: 8,
    backgroundColor: "#fee2e2",
  },
  errorText: { color: "#b91c1c", fontSize: 13 },
  resultCard: {
    marginTop: 20,
    backgroundColor: "#fff",
    borderRadius: 12,
    padding: 18,
    shadowColor: "#000",
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 3,
  },
  badge: {
    alignSelf: "flex-start",
    paddingVertical: 6,
    paddingHorizontal: 14,
    borderRadius: 20,
    marginBottom: 12,
  },
  badgeDeal: { backgroundColor: "#dcfce7" },
  badgeFair: { backgroundColor: "#e0f2fe" },
  badgeOverpriced: { backgroundColor: "#fee2e2" },
  badgeText: { fontWeight: "700", fontSize: 14, color: "#0f172a" },
  resultLabel: { fontSize: 12, color: "#64748b", textTransform: "uppercase" },
  resultValue: { fontSize: 30, fontWeight: "800", color: "#0f172a", marginTop: 2 },
  resultSubValue: { fontSize: 16, fontWeight: "700", color: "#1e293b", marginTop: 2 },
  divider: { height: 1, backgroundColor: "#e2e8f0", marginVertical: 14 },
  compsHeading: { fontSize: 14, fontWeight: "700", color: "#0f172a", marginBottom: 8 },
  compCard: {
    backgroundColor: "#f8fafc",
    borderRadius: 8,
    padding: 10,
    marginBottom: 8,
    borderWidth: 1,
    borderColor: "#e2e8f0",
  },
  compAddress: { fontSize: 14, fontWeight: "700", color: "#0f172a" },
  compMeta: { fontSize: 12, color: "#64748b", marginTop: 2 },
  compPrice: { fontSize: 13, fontWeight: "600", color: "#2563eb", marginTop: 4 },
});
