// Day 02 (rewrite) — House Price Predictor, in C++
// ------------------------------------------------------
// Re-implementation of the original Python / scikit-learn project
// (multiple linear regression on house features) in plain C++17,
// with no external libraries and no Python anywhere.
//
// What it does:
//   * Reads data/houses.csv (120 houses: area, bedrooms, age,
//     distance from city centre, price in lakhs of rupees).
//   * Splits the data 80% train / 20% test, reproducing the exact
//     split the original made with sklearn's train_test_split
//     (test_size=0.2, random_state=42). sklearn shuffles with NumPy's
//     legacy RandomState, which is MT19937 seeded with 42; the shuffle
//     below is a from-scratch copy of that generator, so the 24 test
//     houses are the same ones, in the same order.
//   * Fits ordinary least squares multiple linear regression from
//     scratch: normal equations (X'X)b = X'y, solved with Gaussian
//     elimination and partial pivoting.
//   * Reports R^2, MAE and RMSE on the test set, the regression
//     coefficients, and the price of an example house.
//   * Writes predictions.csv, results.txt and report.html
//     (report.html carries inline SVG scatter charts that replace
//     the original project's PNG charts).
//
// Compile:  g++ -O2 -o predictor main.cpp
// Run:      ./predictor
// (Run from this folder so it finds data/houses.csv.)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// ------------------------------------------------------------------
// MT19937, seeded exactly as NumPy's legacy RandomState(seed) does
// (standard init_genrand). rk_random() is the classic tempered
// generator; rk_interval(max) returns a uniform integer in
// [0, max] by masked rejection sampling, matching NumPy's
// randomkit. Together they reproduce NumPy's RandomState shuffle.
// ------------------------------------------------------------------
struct MT19937 {
    uint32_t mt[624];
    int idx = 624;

    void init_genrand(uint32_t s) {
        mt[0] = s;
        for (int i = 1; i < 624; i++)
            mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
        idx = 624;
    }

    uint32_t random() {
        static const uint32_t mag01[2] = {0u, 0x9908b0dfu};
        if (idx >= 624) {
            int kk;
            for (kk = 0; kk < 227; kk++) {
                uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
                mt[kk] = mt[kk + 397] ^ (y >> 1) ^ mag01[y & 1u];
            }
            for (; kk < 623; kk++) {
                uint32_t y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
                mt[kk] = mt[kk - 227] ^ (y >> 1) ^ mag01[y & 1u];
            }
            uint32_t y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
            mt[623] = mt[396] ^ (y >> 1) ^ mag01[y & 1u];
            idx = 0;
        }
        uint32_t y = mt[idx++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }
};

// Uniform integer in [0, max], NumPy rk_interval style.
uint32_t rk_interval(uint32_t mx, MT19937 &st) {
    uint32_t mask = mx, value;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    mask |= mask >> 8;
    mask |= mask >> 16;
    while (true) {
        value = st.random() & mask;
        if (value <= mx) return value;
    }
}

// Fisher-Yates shuffle, NumPy RandomState.shuffle style:
// for i = n-1 down to 1, swap element i with a random element in [0, i].
void numpy_shuffle(std::vector<int> &a, MT19937 &st) {
    for (int i = (int)a.size() - 1; i > 0; i--) {
        int j = (int)rk_interval((uint32_t)i, st);
        std::swap(a[i], a[j]);
    }
}

// ------------------------------------------------------------------
// Data
// ------------------------------------------------------------------
struct House {
    double area;      // sqft
    int bedrooms;
    double age;       // years
    double distance;  // km from city centre
    double price;     // lakhs of rupees
};

std::vector<House> load_csv(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "Error: cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<House> rows;
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string a, b, c, d, e;
        std::getline(ss, a, ',');
        std::getline(ss, b, ',');
        std::getline(ss, c, ',');
        std::getline(ss, d, ',');
        std::getline(ss, e, ',');
        rows.push_back({std::stod(a), std::stoi(b), std::stod(c),
                        std::stod(d), std::stod(e)});
    }
    return rows;
}

// Features of a house, in the order the original project used them.
std::vector<double> features(const House &h) {
    return {h.area, (double)h.bedrooms, h.age, h.distance};
}

// ------------------------------------------------------------------
// OLS by normal equations, solved with Gaussian elimination
// (partial pivoting). No external linear-algebra library.
// ------------------------------------------------------------------
std::vector<double> solve_linear(std::vector<std::vector<double>> A,
                                 std::vector<double> b) {
    const int n = (int)b.size();
    for (int col = 0; col < n; col++) {
        // Pivot: largest absolute value in this column, rows col..n-1.
        int piv = col;
        for (int r = col + 1; r < n; r++)
            if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        std::swap(A[piv], A[col]);
        std::swap(b[piv], b[col]);
        for (int r = col + 1; r < n; r++) {
            double f = A[r][col] / A[col][col];
            for (int c = col; c < n; c++) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    std::vector<double> x(n, 0.0);
    for (int r = n - 1; r >= 0; r--) {
        double s = b[r];
        for (int c = r + 1; c < n; c++) s -= A[r][c] * x[c];
        x[r] = s / A[r][r];
    }
    return x;
}

// Fit OLS on the training rows. Returns [intercept, coef_area,
// coef_bedrooms, coef_age, coef_distance].
std::vector<double> fit_ols(const std::vector<House> &rows,
                            const std::vector<int> &train_idx) {
    const int p = 5;  // intercept + 4 features
    std::vector<std::vector<double>> xtx(p, std::vector<double>(p, 0.0));
    std::vector<double> xty(p, 0.0);
    for (int idx : train_idx) {
        std::vector<double> x = {1.0};
        for (double f : features(rows[idx])) x.push_back(f);
        double y = rows[idx].price;
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) xtx[i][j] += x[i] * x[j];
            xty[i] += x[i] * y;
        }
    }
    return solve_linear(xtx, xty);
}

double predict(const std::vector<double> &beta, const House &h) {
    std::vector<double> x = {1.0};
    for (double f : features(h)) x.push_back(f);
    double y = 0.0;
    for (size_t i = 0; i < x.size(); i++) y += beta[i] * x[i];
    return y;
}

// ------------------------------------------------------------------
// Small helpers for the HTML report
// ------------------------------------------------------------------
std::string fmt(double v, int decimals) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(decimals) << v;
    return ss.str();
}

std::string svg_scatter_actual_vs_pred(
    const std::vector<std::pair<double, double>> &pts) {
    const int W = 640, H = 460, ML = 70, MR = 20, MT = 30, MB = 60;
    double lo = 1e9, hi = -1e9;
    for (auto &p : pts) {
        lo = std::min({lo, p.first, p.second});
        hi = std::max({hi, p.first, p.second});
    }
    double pad = (hi - lo) * 0.05;
    lo -= pad;
    hi += pad;
    auto X = [&](double v) { return ML + (v - lo) / (hi - lo) * (W - ML - MR); };
    auto Y = [&](double v) { return H - MB - (v - lo) / (hi - lo) * (H - MT - MB); };
    std::ostringstream s;
    s << "<svg width=\"" << W << "\" height=\"" << H
      << "\" viewBox=\"0 0 " << W << " " << H
      << "\" xmlns=\"http://www.w3.org/2000/svg\" role=\"img\" "
         "aria-label=\"Scatter chart of actual versus predicted house prices\">\n";
    s << "<rect x=\"0\" y=\"0\" width=\"" << W << "\" height=\"" << H
      << "\" fill=\"#ffffff\"/>\n";
    // Gridlines and ticks.
    for (int t = 0; t <= 5; t++) {
        double v = lo + (hi - lo) * t / 5.0;
        s << "<line x1=\"" << fmt(X(v), 1) << "\" y1=\"" << fmt(Y(lo), 1)
          << "\" x2=\"" << fmt(X(v), 1) << "\" y2=\"" << fmt(Y(hi), 1)
          << "\" stroke=\"#e5e7eb\"/>\n";
        s << "<line x1=\"" << fmt(X(lo), 1) << "\" y1=\"" << fmt(Y(v), 1)
          << "\" x2=\"" << fmt(X(hi), 1) << "\" y2=\"" << fmt(Y(v), 1)
          << "\" stroke=\"#e5e7eb\"/>\n";
        s << "<text x=\"" << fmt(X(v), 1) << "\" y=\"" << (H - MB + 20)
          << "\" font-size=\"12\" fill=\"#4b5563\" text-anchor=\"middle\">"
          << fmt(v, 0) << "</text>\n";
        s << "<text x=\"" << (ML - 10) << "\" y=\"" << fmt(Y(v) + 4, 1)
          << "\" font-size=\"12\" fill=\"#4b5563\" text-anchor=\"end\">"
          << fmt(v, 0) << "</text>\n";
    }
    // Perfect-prediction diagonal.
    s << "<line x1=\"" << fmt(X(lo), 1) << "\" y1=\"" << fmt(Y(lo), 1)
      << "\" x2=\"" << fmt(X(hi), 1) << "\" y2=\"" << fmt(Y(hi), 1)
      << "\" stroke=\"#c44e52\" stroke-width=\"2\" stroke-dasharray=\"6 4\"/>\n";
    s << "<text x=\"" << fmt(X(hi) - 4, 1) << "\" y=\"" << fmt(Y(hi) + 18, 1)
      << "\" font-size=\"12\" fill=\"#c44e52\" text-anchor=\"end\">Perfect prediction</text>\n";
    // Points.
    for (auto &p : pts)
        s << "<circle cx=\"" << fmt(X(p.first), 1) << "\" cy=\""
          << fmt(Y(p.second), 1)
          << "\" r=\"5\" fill=\"#4c72b0\" fill-opacity=\"0.75\" stroke=\"#ffffff\"/>\n";
    s << "<text x=\"" << (W / 2) << "\" y=\"" << (H - 12)
      << "\" font-size=\"14\" fill=\"#111827\" text-anchor=\"middle\">Actual price (Rs. lakh)</text>\n";
    s << "<text x=\"18\" y=\"" << (H / 2)
      << "\" font-size=\"14\" fill=\"#111827\" text-anchor=\"middle\" "
         "transform=\"rotate(-90 18 " << (H / 2) << ")\">Predicted price (Rs. lakh)</text>\n";
    s << "</svg>\n";
    return s.str();
}

std::string svg_scatter_price_vs_area(const std::vector<House> &rows) {
    const int W = 640, H = 460, ML = 70, MR = 20, MT = 30, MB = 60;
    double xlo = 1e9, xhi = -1e9, ylo = 1e9, yhi = -1e9;
    for (auto &h : rows) {
        xlo = std::min(xlo, h.area);
        xhi = std::max(xhi, h.area);
        ylo = std::min(ylo, h.price);
        yhi = std::max(yhi, h.price);
    }
    double xpad = (xhi - xlo) * 0.05, ypad = (yhi - ylo) * 0.08;
    xlo -= xpad;
    xhi += xpad;
    ylo = std::max(0.0, ylo - ypad);
    yhi += ypad;
    auto X = [&](double v) { return ML + (v - xlo) / (xhi - xlo) * (W - ML - MR); };
    auto Y = [&](double v) { return H - MB - (v - ylo) / (yhi - ylo) * (H - MT - MB); };
    const char *colours[6] = {"", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"};
    std::ostringstream s;
    s << "<svg width=\"" << W << "\" height=\"" << H
      << "\" viewBox=\"0 0 " << W << " " << H
      << "\" xmlns=\"http://www.w3.org/2000/svg\" role=\"img\" "
         "aria-label=\"Scatter chart of house price versus area, coloured by number of bedrooms\">\n";
    s << "<rect x=\"0\" y=\"0\" width=\"" << W << "\" height=\"" << H
      << "\" fill=\"#ffffff\"/>\n";
    for (int t = 0; t <= 5; t++) {
        double v = ylo + (yhi - ylo) * t / 5.0;
        s << "<line x1=\"" << fmt(X(xlo), 1) << "\" y1=\"" << fmt(Y(v), 1)
          << "\" x2=\"" << fmt(X(xhi), 1) << "\" y2=\"" << fmt(Y(v), 1)
          << "\" stroke=\"#e5e7eb\"/>\n";
        s << "<text x=\"" << (ML - 10) << "\" y=\"" << fmt(Y(v) + 4, 1)
          << "\" font-size=\"12\" fill=\"#4b5563\" text-anchor=\"end\">"
          << fmt(v, 0) << "</text>\n";
    }
    for (int t = 0; t <= 5; t++) {
        double v = xlo + (xhi - xlo) * t / 5.0;
        s << "<text x=\"" << fmt(X(v), 1) << "\" y=\"" << (H - MB + 20)
          << "\" font-size=\"12\" fill=\"#4b5563\" text-anchor=\"middle\">"
          << fmt(v, 0) << "</text>\n";
    }
    for (auto &h : rows)
        s << "<circle cx=\"" << fmt(X(h.area), 1) << "\" cy=\""
          << fmt(Y(h.price), 1) << "\" r=\"5\" fill=\""
          << colours[h.bedrooms] << "\" fill-opacity=\"0.8\" stroke=\"#ffffff\"/>\n";
    // Legend.
    int lx = ML + 8;
    for (int b = 1; b <= 5; b++) {
        s << "<circle cx=\"" << lx << "\" cy=\"20\" r=\"5\" fill=\"" << colours[b]
          << "\"/>\n";
        s << "<text x=\"" << (lx + 9) << "\" y=\"24\" font-size=\"12\" fill=\"#374151\">"
          << b << (b == 1 ? " BHK" : " BHK") << "</text>\n";
        lx += 72;
    }
    s << "<text x=\"" << (W / 2) << "\" y=\"" << (H - 12)
      << "\" font-size=\"14\" fill=\"#111827\" text-anchor=\"middle\">Area (sqft)</text>\n";
    s << "<text x=\"18\" y=\"" << (H / 2)
      << "\" font-size=\"14\" fill=\"#111827\" text-anchor=\"middle\" "
         "transform=\"rotate(-90 18 " << (H / 2) << ")\">Price (Rs. lakh)</text>\n";
    s << "</svg>\n";
    return s.str();
}

// ------------------------------------------------------------------
int main() {
    std::vector<House> rows = load_csv("data/houses.csv");
    const int n = (int)rows.size();
    std::cout << "Total houses: " << n << "\n";

    // Train / test split: 80% train, 20% test, random_state 42,
    // reproducing sklearn's train_test_split exactly (see header).
    std::vector<int> perm(n);
    for (int i = 0; i < n; i++) perm[i] = i;
    MT19937 rng;
    rng.init_genrand(42);
    numpy_shuffle(perm, rng);
    const int n_test = (int)std::ceil(0.2 * n);  // 24
    const int n_train = n - n_test;              // 96
    std::vector<int> test_idx(perm.begin(), perm.begin() + n_test);
    std::vector<int> train_idx(perm.begin() + n_test, perm.end());
    std::cout << "Train: " << n_train << " houses, Test: " << n_test
              << " houses\n\n";

    // Fit OLS on the training houses.
    std::vector<double> beta = fit_ols(rows, train_idx);

    // Predict on the test houses and score the model.
    std::vector<double> y_pred;
    double sse = 0.0, sae = 0.0, sse_rmse = 0.0, y_mean = 0.0, sst = 0.0;
    for (int idx : test_idx) y_mean += rows[idx].price;
    y_mean /= n_test;
    std::vector<std::pair<double, double>> actual_vs_pred;
    for (int idx : test_idx) {
        double p = predict(beta, rows[idx]);
        y_pred.push_back(p);
        double err = rows[idx].price - p;
        sse += err * err;
        sae += std::fabs(err);
        sst += (rows[idx].price - y_mean) * (rows[idx].price - y_mean);
        actual_vs_pred.push_back({rows[idx].price, p});
    }
    double r2 = 1.0 - sse / sst;
    double mae = sae / n_test;
    double rmse = std::sqrt(sse / n_test);

    const char *names[4] = {"Area_sqft", "Bedrooms", "Age_years", "Distance_km"};

    std::ostringstream out;
    out << std::fixed;
    out << "House Price Predictor (C++ rewrite of Day 02)\n";
    out << "=============================================\n";
    out << "Total houses: " << n << "\n";
    out << "Train: " << n_train << " houses, Test: " << n_test << " houses\n\n";
    out << "R^2 score: " << std::setprecision(3) << r2 << "\n";
    out << "MAE: Rs. " << std::setprecision(2) << mae
        << " lakh  (average error)\n";
    out << "RMSE: Rs. " << std::setprecision(2) << rmse << " lakh\n\n";
    out << "Feature coefficients (Rs. lakh per unit):\n";
    for (int i = 0; i < 4; i++)
        out << "  " << names[i] << ": " << std::setprecision(3) << beta[i + 1]
            << "\n";
    out << "Intercept: Rs. " << std::setprecision(2) << beta[0] << " lakh\n";

    // Example: an 1800 sqft, 3 BHK, 5-year-old house, 4 km away.
    House example{1800, 3, 5, 4, 0};
    double example_price = predict(beta, example);
    out << "\nExample house (1800 sqft, 3 BHK, 5 yrs old, 4 km): Rs. "
        << std::setprecision(2) << example_price << " lakh\n";

    std::cout << out.str();
    std::cout << "\nDone! Predictions saved: predictions.csv\n";
    std::cout << "Results saved: results.txt\n";
    std::cout << "Report saved: report.html\n";

    // predictions.csv — actual vs predicted, test houses in split order.
    {
        std::ofstream f("predictions.csv");
        f << "Area_sqft,Bedrooms,Age_years,Distance_km,Actual_lakh,Predicted_lakh\n";
        for (size_t k = 0; k < test_idx.size(); k++) {
            const House &h = rows[test_idx[k]];
            f << std::fixed << std::setprecision(1) << h.area << ","
              << h.bedrooms << "," << std::setprecision(1) << h.age << ","
              << std::setprecision(1) << h.distance << ","
              << std::setprecision(2) << h.price << ","
              << std::setprecision(2) << y_pred[k] << "\n";
        }
    }

    // results.txt — the console report above.
    {
        std::ofstream f("results.txt");
        f << out.str();
    }

    // report.html — metrics, coefficients and inline SVG charts.
    {
        std::ofstream f("report.html");
        f << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
             "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
             "<title>House Price Predictor — C++ Rewrite (Day 02)</title>\n"
             "<style>\n"
             "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;"
             "max-width:760px;margin:40px auto;padding:0 20px;color:#111827;line-height:1.6;}\n"
             "h1{font-size:28px;margin-bottom:4px;} h2{font-size:20px;margin-top:36px;}\n"
             ".sub{color:#4b5563;margin-top:0;}\n"
             "table{border-collapse:collapse;margin:12px 0;}\n"
             "td,th{border:1px solid #d1d5db;padding:8px 14px;text-align:left;}\n"
             "th{background:#f3f4f6;}\n"
             ".metric{font-size:18px;} .metric b{font-size:22px;}\n"
             "svg{max-width:100%;height:auto;border:1px solid #e5e7eb;border-radius:8px;}\n"
             "code{background:#f3f4f6;padding:2px 6px;border-radius:4px;}\n"
             "pre{background:#f3f4f6;padding:12px;border-radius:8px;overflow:auto;}\n"
             "</style>\n</head>\n<body>\n";
        f << "<h1>House Price Predictor</h1>\n"
             "<p class=\"sub\">Day 02 daily project, rewritten in C++ — same data, same "
             "model, same results. Multiple linear regression on 120 houses.</p>\n";
        f << "<h2>Results (test set, 24 houses)</h2>\n";
        f << "<p class=\"metric\">R&sup2; score: <b>" << fmt(r2, 3)
          << "</b> — the model explains " << fmt(r2 * 100, 1)
          << "% of the variation in price.</p>\n";
        f << "<p class=\"metric\">Average error (MAE): <b>Rs. " << fmt(mae, 2)
          << " lakh</b></p>\n";
        f << "<p class=\"metric\">RMSE: <b>Rs. " << fmt(rmse, 2) << " lakh</b></p>\n";
        f << "<table>\n<tr><th>Feature</th><th>Effect on price (Rs. lakh per unit)</th></tr>\n";
        for (int i = 0; i < 4; i++)
            f << "<tr><td>" << names[i] << "</td><td>" << fmt(beta[i + 1], 3)
              << "</td></tr>\n";
        f << "<tr><td>Intercept</td><td>" << fmt(beta[0], 2) << "</td></tr>\n</table>\n";
        f << "<p>Example: an 1800 sqft, 3 BHK, 5-year-old house, 4 km away "
             "&rarr; <b>Rs. "
          << fmt(example_price, 2) << " lakh</b>.</p>\n";
        f << "<h2>Chart 1 — Actual vs Predicted Price</h2>\n<p>Each dot is one "
             "test house. The dashed line is a perfect prediction.</p>\n";
        f << svg_scatter_actual_vs_pred(actual_vs_pred);
        f << "<h2>Chart 2 — House Price vs Area</h2>\n<p>All 120 houses, "
             "coloured by number of bedrooms.</p>\n";
        f << svg_scatter_price_vs_area(rows);
        f << "<h2>How it was built</h2>\n"
             "<p>Plain C++17 with no external libraries. The data is split 80% "
             "train / 20% test with the same shuffle the original Python version "
             "used (random_state 42, reproduced here with a from-scratch MT19937 "
             "generator matching NumPy's legacy RandomState), so the 24 test "
             "houses are identical. Ordinary least squares is solved from scratch "
             "with the normal equations and Gaussian elimination. Full details "
             "and build steps are in <code>README.md</code>.</p>\n"
             "<pre>g++ -O2 -o predictor main.cpp\n./predictor</pre>\n"
             "<p>Outputs: <code>predictions.csv</code> (actual vs predicted "
             "prices for the test houses), <code>results.txt</code> (the metrics "
             "above) and this report.</p>\n"
             "</body>\n</html>\n";
    }
    return 0;
}
