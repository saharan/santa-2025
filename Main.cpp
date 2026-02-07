#include <fstream>
#include <iostream>
#include <vector>
#if ONLINE_JUDGE
#define NDEBUG
#pragma GCC target("avx2,fma")
#pragma GCC optimize("O3")
#pragma GCC optimize("unroll-loops")
#else
#undef NDEBUG
#endif

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

#include "Main.h"

//
// --- macros ---
//

#define rep(i, from, until) for (int i = (from); i < (until); i++)
#define repr(i, from, until) for (int i = (until) - 1; i >= (from); i--)
#define rep0(i, until) rep(i, 0, until)
#define rep0r(i, until) repr(i, 0, until)

// --------------------------------------------------
// main part
// --------------------------------------------------

// define N and stuff here
constexpr double INF = 1e9;
constexpr double SEPARATION = 4e-7;
constexpr double EPS = 1e-8;
constexpr double SAFE_EPS = 4 * EPS;
constexpr double SLOP = 0.001;
constexpr double PI = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;
constexpr int MAX_V = 16;
constexpr int MAX_POLYS = 5;

using verts = fast_vector<vec2, MAX_V>;

constexpr verts ORIG_VS = {
	{0.0, 0.8},
	{0.125, 0.5},
	{0.0625, 0.5},
	{0.2, 0.25},
	{0.1, 0.25},
	{0.35, 0.0},
	{0.075, 0.0},
	{0.075, -0.2},
	{0.0, -0.2},
	{-0.075, -0.2},
	{-0.075, 0.0},
	{-0.35, 0.0},
	{-0.1, 0.25},
	{-0.2, 0.25},
	{-0.0625, 0.5},
	{-0.125, 0.5},
};

constexpr verts VS = {
	{0.0, 0.5},
	{0.125, 0.2},
	{0.0625, 0.2},
	{0.2, -0.05},
	{0.1, -0.05},
	{0.35, -0.3},
	{0.075, -0.3},
	{0.075, -0.5},
	{0.0, -0.5},
	{-0.075, -0.5},
	{-0.075, -0.3},
	{-0.35, -0.3},
	{-0.1, -0.05},
	{-0.2, -0.05},
	{-0.0625, 0.2},
	{-0.125, 0.2},
};

const array<fast_vector<int, MAX_V>, MAX_POLYS> INDICES = {{
	{0, 2, 4, 6, 8, 10, 12, 14}, // core
	{0, 1, 15}, // top
	{2, 3, 13, 14}, // middle
	{4, 5, 11, 12}, // bottom
	{6, 7, 9, 10}, // trunk
}};

struct Transform {
	vec2 pos;
	double s;
	double c;
	double ang;

	Transform() : pos(0, 0), s(0), c(1), ang(0) {
	}

	Transform(const vec2& pos, double angle) : pos(pos), s(sin(angle)), c(cos(angle)), ang(angle) {
	}

	Transform(const vec2& pos, double s, double c, double ang) : pos(pos), s(s), c(c), ang(ang) {
	}

	vec2 operator*(const vec2& a) const {
		return {pos.x + c * a.x - s * a.y, pos.y + s * a.x + c * a.y};
	}

	Transform operator*(const Transform& t) const {
		return {(*this) * t.pos, s * t.c + c * t.s, c * t.c - s * t.s, ang + t.ang};
	}

	Transform inv() const {
		return {{-pos.x * c - pos.y * s, pos.x * s - pos.y * c}, -s, c, -ang};
	}

	Transform dual() const {
		return {{-pos.x, -pos.y}, -s, -c, ang + PI};
	}

	void update() {
		while (ang < -PI)
			ang += TWO_PI;
		while (ang > PI)
			ang -= TWO_PI;
		s = sin(ang);
		c = cos(ang);
	}

	void updatef() {
		while (ang < -PI)
			ang += TWO_PI;
		while (ang > PI)
			ang -= TWO_PI;
		float fang = (float) ang;
		s = sin(fang);
		c = cos(fang);
	}

	Transform getOriginalTransform() const {
		Transform tmp = *this;
		tmp.pos = {0, 0};
		vec2 shift = tmp * (ORIG_VS[0] - VS[0]);
		assert_lt(abs(s - sin(ang)), 1e-9);
		assert_lt(abs(c - cos(ang)), 1e-9);
		return {pos - shift, s, c, ang};
	}

	Transform getTransformedTransform() const {
		Transform tmp = *this;
		tmp.pos = {0, 0};
		vec2 shift = tmp * (VS[0] - ORIG_VS[0]);
		assert_lt(abs(s - sin(ang)), 1e-9);
		assert_lt(abs(c - cos(ang)), 1e-9);
		return {pos - shift, s, c, ang};
	}

	friend ostream& operator<<(ostream& out, const Transform& tf) {
		out << "(" << tf.pos << ", " << tf.ang << ")";
		return out;
	}
};

struct Aabb {
	vec2 mins;
	vec2 maxs;

	void clear() {
		mins = {INF, INF};
		maxs = {-INF, -INF};
	}

	void expand(const vec2& p) {
		mins = mins.min(p);
		maxs = maxs.max(p);
	}

	void fatten(double r) {
		mins -= r;
		maxs += r;
	}

	bool intersects(const Aabb& a) const {
		return maxs.x >= a.mins.x && mins.x <= a.maxs.x && maxs.y >= a.mins.y && mins.y <= a.maxs.y;
	}

	bool intersects(const vec2& p) const {
		return p.x >= mins.x && p.x <= maxs.x && p.y >= mins.y && p.y <= maxs.y;
	}
};

struct Polygon {
	int n = 0; // number of vertices
	verts vs; // vertex positions
	verts ns; // normals
	double vns[MAX_V]; // dot(vs[i], ns[i])
	Aabb aabb;

	void computeNormals() {
		n = len(vs);
		ns.clear();
		rep0(i, n) {
			vec2 a = vs[i];
			vec2 b = vs[(i + 1) % n];
			vec2 edge = b - a;
			vec2 n = edge.star().normalize();
			ns.push_back(n);
			vns[i] = a.dot(n);
		}
	}

	bool isInside(vec2 p) const {
		if (n == 0)
			return false;
		if (!aabb.intersects({p, p}))
			return false;
		rep0(i, n) {
			const vec2& v = vs[i];
			const vec2& normal = ns[i];
			double d = (p - v).dot(normal);
			if (d > 0)
				return false;
		}
		return true;
	}

	void from(const Polygon& p, const Transform& tf) {
		const int nn = p.n;
		n = nn;

		vs.clear();
		ns.clear();

		const double px = tf.pos.x;
		const double py = tf.pos.y;
		const double c = tf.c;
		const double s = tf.s;

		for (int i = 0; i < nn; ++i) {
			const vec2& v0 = p.vs[i];
			const double x = v0.x;
			const double y = v0.y;

			// v' = R * v + pos
			const double tx = px + c * x - s * y;
			const double ty = py + s * x + c * y;
			vs.emplace_back(tx, ty);

			const vec2& n0 = p.ns[i];
			const double nx = n0.x;
			const double ny = n0.y;

			// n' = R * n
			const double tnx = c * nx - s * ny;
			const double tny = s * nx + c * ny;
			ns.emplace_back(tnx, tny);
			vns[i] = tx * tnx + ty * tny;
		}
	}

	void from(const verts& verts, const Transform& tf) {
		const int nn = len(verts);
		n = nn;
		vs.clear();

		const double px = tf.pos.x;
		const double py = tf.pos.y;
		const double c = tf.c;
		const double s = tf.s;

		for (int i = 0; i < nn; ++i) {
			const vec2& v0 = verts[i];
			const double x = v0.x;
			const double y = v0.y;
			const double tx = px + c * x - s * y;
			const double ty = py + s * x + c * y;
			vs.emplace_back(tx, ty);
		}
		computeNormals();
	}

	void updateAabb() {
		if (n == 0) {
			aabb.clear();
			return;
		}

		double minx = INF;
		double miny = INF;
		double maxx = -INF;
		double maxy = -INF;

		const vec2* ptr = &vs[0];

		__m256d vMinX = _mm256_set1_pd(INF);
		__m256d vMinY = _mm256_set1_pd(INF);
		__m256d vMaxX = _mm256_set1_pd(-INF);
		__m256d vMaxY = _mm256_set1_pd(-INF);

		int i = 0;
		const int limit = (n / 4) * 4;

		for (; i < limit; i += 4) {
			const vec2& v0 = ptr[i + 0];
			const vec2& v1 = ptr[i + 1];
			const vec2& v2 = ptr[i + 2];
			const vec2& v3 = ptr[i + 3];

			const __m256d vx = _mm256_setr_pd(v0.x, v1.x, v2.x, v3.x);
			const __m256d vy = _mm256_setr_pd(v0.y, v1.y, v2.y, v3.y);

			vMinX = _mm256_min_pd(vMinX, vx);
			vMaxX = _mm256_max_pd(vMaxX, vx);
			vMinY = _mm256_min_pd(vMinY, vy);
			vMaxY = _mm256_max_pd(vMaxY, vy);
		}

		alignas(32) double tx[4];
		alignas(32) double ty[4];

		_mm256_store_pd(tx, vMinX);
		for (int k = 0; k < 4; ++k)
			if (tx[k] < minx)
				minx = tx[k];

		_mm256_store_pd(tx, vMaxX);
		for (int k = 0; k < 4; ++k)
			if (tx[k] > maxx)
				maxx = tx[k];

		_mm256_store_pd(ty, vMinY);
		for (int k = 0; k < 4; ++k)
			if (ty[k] < miny)
				miny = ty[k];

		_mm256_store_pd(ty, vMaxY);
		for (int k = 0; k < 4; ++k)
			if (ty[k] > maxy)
				maxy = ty[k];

		for (; i < n; ++i) {
			const vec2& v = ptr[i];
			if (v.x < minx)
				minx = v.x;
			if (v.x > maxx)
				maxx = v.x;
			if (v.y < miny)
				miny = v.y;
			if (v.y > maxy)
				maxy = v.y;
		}

		aabb.mins = {minx - SLOP, miny - SLOP};
		aabb.maxs = {maxx + SLOP, maxy + SLOP};
	}
};

struct ContactPoint {
	vec2 p1;
	vec2 p2;
	vec2 n;
	double depth = 0;
	double impulse = 0;
	vec2 lp1;
	vec2 lp2;

	void computeLocalPoints(const Transform& tf1, const Transform& tf2) {
		Transform inv1 = tf1.inv();
		Transform inv2 = tf2.inv();
		lp1 = inv1 * p1;
		lp2 = inv2 * p2;
	}

	void updateDepth(const Transform& tf1, const Transform& tf2) {
		vec2 p1 = tf1 * lp1;
		vec2 p2 = tf2 * lp2;
		depth = (p2 - p1).dot(n);
	}
};

struct Collider {
	fast_vector<ContactPoint, 2> cps;

	struct Witness {
		char data;

		Witness() : data((char) 0xff) {
		}

		Witness(int i1, int i2) {
			data = (char) ((i1 & 0xf) | (i2 & 0xf) << 4);
		}

		bool isValid(Polygon& p1, Polygon& p2) const {
			int i1 = data & 0xf;
			int i2 = (data >> 4) & 0xf;
			return (i1 == 0xf) != (i2 == 0xf) && (i1 < p1.n || i2 < p2.n);
		}
	};

	bool testSeparation(const Polygon& p1, const Polygon& p2, const Witness& witness) {
		int i1 = witness.data & 0xf;
		if (i1 != 0xf) {
			assert_size(i1, p1.n);
			double minDist = computeSeparationMinDist(p2, p1.vs[i1], p1.ns[i1]);
			return minDist > SLOP;
		} else {
			int i2 = (witness.data >> 4) & 0xf;
			assert_size(i2, p2.n);
			double minDist = computeSeparationMinDist(p1, p2.vs[i2], p2.ns[i2]);
			return minDist > SLOP;
		}
	}

	Witness collide(const Polygon& p1, const Polygon& p2) {
		cps.clear();
		auto [d1, i1] = computeSeparation(p1, p2);
		if (d1 < -SLOP)
			return {(char) i1, -1};
		auto [d2, i2] = computeSeparation(p2, p1);
		if (d2 < -SLOP)
			return {-1, (char) i2};
		if (d1 < d2) {
			auto refNormal = p1.ns[i1];
			// reference edge
			auto r1 = p1.vs[i1];
			auto r2 = p1.vs[(i1 + 1) % p1.n];
			// incident edge
			int inc = computeIncidentEdge(refNormal, p2);
			auto inc1 = p2.vs[inc];
			auto inc2 = p2.vs[(inc + 1) % p2.n];
			clipEdge(true, r1, r2, inc1, inc2, refNormal);
			return {(char) i1, -1};
		} else {
			auto refNormal = p2.ns[i2];
			// reference edge
			auto r1 = p2.vs[i2];
			auto r2 = p2.vs[(i2 + 1) % p2.n];
			// incident edge
			int inc = computeIncidentEdge(refNormal, p1);
			auto inc1 = p1.vs[inc];
			auto inc2 = p1.vs[(inc + 1) % p1.n];
			clipEdge(false, r1, r2, inc1, inc2, refNormal);
			return {-1, (char) i2};
		}
	}

private:
	pdi sep33(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 3);
		assert_eq(p2.n, 3);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		return {minDepth, minIndex};
	}

	pdi sep34(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 3);
		assert_eq(p2.n, 4);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double v3x = p2.vs[3].x;
		double v3y = p2.vs[3].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v3x * n0x + v3y * n0y;
		d1 = v3x * n1x + v3y * n1y;
		d2 = v3x * n2x + v3y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		return {minDepth, minIndex};
	}

	pdi sep38(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 3);
		assert_eq(p2.n, 8);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double v3x = p2.vs[3].x;
		double v3y = p2.vs[3].y;
		double v4x = p2.vs[4].x;
		double v4y = p2.vs[4].y;
		double v5x = p2.vs[5].x;
		double v5y = p2.vs[5].y;
		double v6x = p2.vs[6].x;
		double v6y = p2.vs[6].y;
		double v7x = p2.vs[7].x;
		double v7y = p2.vs[7].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v3x * n0x + v3y * n0y;
		d1 = v3x * n1x + v3y * n1y;
		d2 = v3x * n2x + v3y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v4x * n0x + v4y * n0y;
		d1 = v4x * n1x + v4y * n1y;
		d2 = v4x * n2x + v4y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v5x * n0x + v5y * n0y;
		d1 = v5x * n1x + v5y * n1y;
		d2 = v5x * n2x + v5y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v6x * n0x + v6y * n0y;
		d1 = v6x * n1x + v6y * n1y;
		d2 = v6x * n2x + v6y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		d0 = v7x * n0x + v7y * n0y;
		d1 = v7x * n1x + v7y * n1y;
		d2 = v7x * n2x + v7y * n2y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		return {minDepth, minIndex};
	}

	pdi sep43(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 4);
		assert_eq(p2.n, 3);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double n3x = p1.ns[3].x;
		double n3y = p1.ns[3].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double vn3 = p1.vns[3];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double m3 = v0x * n3x + v0y * n3y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		double d3 = v1x * n3x + v1y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		d3 = v2x * n3x + v2y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		m3 = vn3 - m3;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		if (m3 < minDepth) {
			minDepth = m3;
			minIndex = 3;
		}
		return {minDepth, minIndex};
	}

	pdi sep44(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 4);
		assert_eq(p2.n, 4);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double n3x = p1.ns[3].x;
		double n3y = p1.ns[3].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double vn3 = p1.vns[3];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double v3x = p2.vs[3].x;
		double v3y = p2.vs[3].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double m3 = v0x * n3x + v0y * n3y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		double d3 = v1x * n3x + v1y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		d3 = v2x * n3x + v2y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v3x * n0x + v3y * n0y;
		d1 = v3x * n1x + v3y * n1y;
		d2 = v3x * n2x + v3y * n2y;
		d3 = v3x * n3x + v3y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		m3 = vn3 - m3;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		if (m3 < minDepth) {
			minDepth = m3;
			minIndex = 3;
		}
		return {minDepth, minIndex};
	}

	pdi sep48(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 4);
		assert_eq(p2.n, 8);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double n3x = p1.ns[3].x;
		double n3y = p1.ns[3].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double vn3 = p1.vns[3];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double v3x = p2.vs[3].x;
		double v3y = p2.vs[3].y;
		double v4x = p2.vs[4].x;
		double v4y = p2.vs[4].y;
		double v5x = p2.vs[5].x;
		double v5y = p2.vs[5].y;
		double v6x = p2.vs[6].x;
		double v6y = p2.vs[6].y;
		double v7x = p2.vs[7].x;
		double v7y = p2.vs[7].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double m3 = v0x * n3x + v0y * n3y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		double d3 = v1x * n3x + v1y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		d3 = v2x * n3x + v2y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v3x * n0x + v3y * n0y;
		d1 = v3x * n1x + v3y * n1y;
		d2 = v3x * n2x + v3y * n2y;
		d3 = v3x * n3x + v3y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v4x * n0x + v4y * n0y;
		d1 = v4x * n1x + v4y * n1y;
		d2 = v4x * n2x + v4y * n2y;
		d3 = v4x * n3x + v4y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v5x * n0x + v5y * n0y;
		d1 = v5x * n1x + v5y * n1y;
		d2 = v5x * n2x + v5y * n2y;
		d3 = v5x * n3x + v5y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v6x * n0x + v6y * n0y;
		d1 = v6x * n1x + v6y * n1y;
		d2 = v6x * n2x + v6y * n2y;
		d3 = v6x * n3x + v6y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		d0 = v7x * n0x + v7y * n0y;
		d1 = v7x * n1x + v7y * n1y;
		d2 = v7x * n2x + v7y * n2y;
		d3 = v7x * n3x + v7y * n3y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		m3 = vn3 - m3;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		if (m3 < minDepth) {
			minDepth = m3;
			minIndex = 3;
		}
		return {minDepth, minIndex};
	}

	pdi sep83(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 8);
		assert_eq(p2.n, 3);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double n3x = p1.ns[3].x;
		double n3y = p1.ns[3].y;
		double n4x = p1.ns[4].x;
		double n4y = p1.ns[4].y;
		double n5x = p1.ns[5].x;
		double n5y = p1.ns[5].y;
		double n6x = p1.ns[6].x;
		double n6y = p1.ns[6].y;
		double n7x = p1.ns[7].x;
		double n7y = p1.ns[7].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double vn3 = p1.vns[3];
		double vn4 = p1.vns[4];
		double vn5 = p1.vns[5];
		double vn6 = p1.vns[6];
		double vn7 = p1.vns[7];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double m3 = v0x * n3x + v0y * n3y;
		double m4 = v0x * n4x + v0y * n4y;
		double m5 = v0x * n5x + v0y * n5y;
		double m6 = v0x * n6x + v0y * n6y;
		double m7 = v0x * n7x + v0y * n7y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		double d3 = v1x * n3x + v1y * n3y;
		double d4 = v1x * n4x + v1y * n4y;
		double d5 = v1x * n5x + v1y * n5y;
		double d6 = v1x * n6x + v1y * n6y;
		double d7 = v1x * n7x + v1y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		d3 = v2x * n3x + v2y * n3y;
		d4 = v2x * n4x + v2y * n4y;
		d5 = v2x * n5x + v2y * n5y;
		d6 = v2x * n6x + v2y * n6y;
		d7 = v2x * n7x + v2y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		m3 = vn3 - m3;
		m4 = vn4 - m4;
		m5 = vn5 - m5;
		m6 = vn6 - m6;
		m7 = vn7 - m7;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		if (m3 < minDepth) {
			minDepth = m3;
			minIndex = 3;
		}
		if (m4 < minDepth) {
			minDepth = m4;
			minIndex = 4;
		}
		if (m5 < minDepth) {
			minDepth = m5;
			minIndex = 5;
		}
		if (m6 < minDepth) {
			minDepth = m6;
			minIndex = 6;
		}
		if (m7 < minDepth) {
			minDepth = m7;
			minIndex = 7;
		}
		return {minDepth, minIndex};
	}

	pdi sep84(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 8);
		assert_eq(p2.n, 4);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double n3x = p1.ns[3].x;
		double n3y = p1.ns[3].y;
		double n4x = p1.ns[4].x;
		double n4y = p1.ns[4].y;
		double n5x = p1.ns[5].x;
		double n5y = p1.ns[5].y;
		double n6x = p1.ns[6].x;
		double n6y = p1.ns[6].y;
		double n7x = p1.ns[7].x;
		double n7y = p1.ns[7].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double vn3 = p1.vns[3];
		double vn4 = p1.vns[4];
		double vn5 = p1.vns[5];
		double vn6 = p1.vns[6];
		double vn7 = p1.vns[7];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double v3x = p2.vs[3].x;
		double v3y = p2.vs[3].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double m3 = v0x * n3x + v0y * n3y;
		double m4 = v0x * n4x + v0y * n4y;
		double m5 = v0x * n5x + v0y * n5y;
		double m6 = v0x * n6x + v0y * n6y;
		double m7 = v0x * n7x + v0y * n7y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		double d3 = v1x * n3x + v1y * n3y;
		double d4 = v1x * n4x + v1y * n4y;
		double d5 = v1x * n5x + v1y * n5y;
		double d6 = v1x * n6x + v1y * n6y;
		double d7 = v1x * n7x + v1y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		d3 = v2x * n3x + v2y * n3y;
		d4 = v2x * n4x + v2y * n4y;
		d5 = v2x * n5x + v2y * n5y;
		d6 = v2x * n6x + v2y * n6y;
		d7 = v2x * n7x + v2y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v3x * n0x + v3y * n0y;
		d1 = v3x * n1x + v3y * n1y;
		d2 = v3x * n2x + v3y * n2y;
		d3 = v3x * n3x + v3y * n3y;
		d4 = v3x * n4x + v3y * n4y;
		d5 = v3x * n5x + v3y * n5y;
		d6 = v3x * n6x + v3y * n6y;
		d7 = v3x * n7x + v3y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		m3 = vn3 - m3;
		m4 = vn4 - m4;
		m5 = vn5 - m5;
		m6 = vn6 - m6;
		m7 = vn7 - m7;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		if (m3 < minDepth) {
			minDepth = m3;
			minIndex = 3;
		}
		if (m4 < minDepth) {
			minDepth = m4;
			minIndex = 4;
		}
		if (m5 < minDepth) {
			minDepth = m5;
			minIndex = 5;
		}
		if (m6 < minDepth) {
			minDepth = m6;
			minIndex = 6;
		}
		if (m7 < minDepth) {
			minDepth = m7;
			minIndex = 7;
		}
		return {minDepth, minIndex};
	}

	pdi sep88(const Polygon& p1, const Polygon& p2) {
		assert_eq(p1.n, 8);
		assert_eq(p2.n, 8);
		double n0x = p1.ns[0].x;
		double n0y = p1.ns[0].y;
		double n1x = p1.ns[1].x;
		double n1y = p1.ns[1].y;
		double n2x = p1.ns[2].x;
		double n2y = p1.ns[2].y;
		double n3x = p1.ns[3].x;
		double n3y = p1.ns[3].y;
		double n4x = p1.ns[4].x;
		double n4y = p1.ns[4].y;
		double n5x = p1.ns[5].x;
		double n5y = p1.ns[5].y;
		double n6x = p1.ns[6].x;
		double n6y = p1.ns[6].y;
		double n7x = p1.ns[7].x;
		double n7y = p1.ns[7].y;
		double vn0 = p1.vns[0];
		double vn1 = p1.vns[1];
		double vn2 = p1.vns[2];
		double vn3 = p1.vns[3];
		double vn4 = p1.vns[4];
		double vn5 = p1.vns[5];
		double vn6 = p1.vns[6];
		double vn7 = p1.vns[7];
		double v0x = p2.vs[0].x;
		double v0y = p2.vs[0].y;
		double v1x = p2.vs[1].x;
		double v1y = p2.vs[1].y;
		double v2x = p2.vs[2].x;
		double v2y = p2.vs[2].y;
		double v3x = p2.vs[3].x;
		double v3y = p2.vs[3].y;
		double v4x = p2.vs[4].x;
		double v4y = p2.vs[4].y;
		double v5x = p2.vs[5].x;
		double v5y = p2.vs[5].y;
		double v6x = p2.vs[6].x;
		double v6y = p2.vs[6].y;
		double v7x = p2.vs[7].x;
		double v7y = p2.vs[7].y;
		double m0 = v0x * n0x + v0y * n0y;
		double m1 = v0x * n1x + v0y * n1y;
		double m2 = v0x * n2x + v0y * n2y;
		double m3 = v0x * n3x + v0y * n3y;
		double m4 = v0x * n4x + v0y * n4y;
		double m5 = v0x * n5x + v0y * n5y;
		double m6 = v0x * n6x + v0y * n6y;
		double m7 = v0x * n7x + v0y * n7y;
		double d0 = v1x * n0x + v1y * n0y;
		double d1 = v1x * n1x + v1y * n1y;
		double d2 = v1x * n2x + v1y * n2y;
		double d3 = v1x * n3x + v1y * n3y;
		double d4 = v1x * n4x + v1y * n4y;
		double d5 = v1x * n5x + v1y * n5y;
		double d6 = v1x * n6x + v1y * n6y;
		double d7 = v1x * n7x + v1y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v2x * n0x + v2y * n0y;
		d1 = v2x * n1x + v2y * n1y;
		d2 = v2x * n2x + v2y * n2y;
		d3 = v2x * n3x + v2y * n3y;
		d4 = v2x * n4x + v2y * n4y;
		d5 = v2x * n5x + v2y * n5y;
		d6 = v2x * n6x + v2y * n6y;
		d7 = v2x * n7x + v2y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v3x * n0x + v3y * n0y;
		d1 = v3x * n1x + v3y * n1y;
		d2 = v3x * n2x + v3y * n2y;
		d3 = v3x * n3x + v3y * n3y;
		d4 = v3x * n4x + v3y * n4y;
		d5 = v3x * n5x + v3y * n5y;
		d6 = v3x * n6x + v3y * n6y;
		d7 = v3x * n7x + v3y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v4x * n0x + v4y * n0y;
		d1 = v4x * n1x + v4y * n1y;
		d2 = v4x * n2x + v4y * n2y;
		d3 = v4x * n3x + v4y * n3y;
		d4 = v4x * n4x + v4y * n4y;
		d5 = v4x * n5x + v4y * n5y;
		d6 = v4x * n6x + v4y * n6y;
		d7 = v4x * n7x + v4y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v5x * n0x + v5y * n0y;
		d1 = v5x * n1x + v5y * n1y;
		d2 = v5x * n2x + v5y * n2y;
		d3 = v5x * n3x + v5y * n3y;
		d4 = v5x * n4x + v5y * n4y;
		d5 = v5x * n5x + v5y * n5y;
		d6 = v5x * n6x + v5y * n6y;
		d7 = v5x * n7x + v5y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v6x * n0x + v6y * n0y;
		d1 = v6x * n1x + v6y * n1y;
		d2 = v6x * n2x + v6y * n2y;
		d3 = v6x * n3x + v6y * n3y;
		d4 = v6x * n4x + v6y * n4y;
		d5 = v6x * n5x + v6y * n5y;
		d6 = v6x * n6x + v6y * n6y;
		d7 = v6x * n7x + v6y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		d0 = v7x * n0x + v7y * n0y;
		d1 = v7x * n1x + v7y * n1y;
		d2 = v7x * n2x + v7y * n2y;
		d3 = v7x * n3x + v7y * n3y;
		d4 = v7x * n4x + v7y * n4y;
		d5 = v7x * n5x + v7y * n5y;
		d6 = v7x * n6x + v7y * n6y;
		d7 = v7x * n7x + v7y * n7y;
		m0 = min(m0, d0);
		m1 = min(m1, d1);
		m2 = min(m2, d2);
		m3 = min(m3, d3);
		m4 = min(m4, d4);
		m5 = min(m5, d5);
		m6 = min(m6, d6);
		m7 = min(m7, d7);
		m0 = vn0 - m0;
		m1 = vn1 - m1;
		m2 = vn2 - m2;
		m3 = vn3 - m3;
		m4 = vn4 - m4;
		m5 = vn5 - m5;
		m6 = vn6 - m6;
		m7 = vn7 - m7;
		double minDepth = m0;
		int minIndex = 0;
		if (m1 < minDepth) {
			minDepth = m1;
			minIndex = 1;
		}
		if (m2 < minDepth) {
			minDepth = m2;
			minIndex = 2;
		}
		if (m3 < minDepth) {
			minDepth = m3;
			minIndex = 3;
		}
		if (m4 < minDepth) {
			minDepth = m4;
			minIndex = 4;
		}
		if (m5 < minDepth) {
			minDepth = m5;
			minIndex = 5;
		}
		if (m6 < minDepth) {
			minDepth = m6;
			minIndex = 6;
		}
		if (m7 < minDepth) {
			minDepth = m7;
			minIndex = 7;
		}
		return {minDepth, minIndex};
	}

	static inline double computeSeparationMinDist(const Polygon& p2, const vec2& p, const vec2& n) {
		if (p2.n == 3)
			return csmdist3(p2, p, n);
		else if (p2.n == 4)
			return csmdist4(p2, p, n);
		else if (p2.n == 8)
			return csmdist8(p2, p, n);
		fail();

		const double nx = n.x;
		const double ny = n.y;
		const double pn = p.x * nx + p.y * ny; // p.n

		const int n2 = p2.n;
		double minDist = INF;

		rep0(j, n2) {
			const vec2& v = p2.vs[j];
			const double vn = v.x * nx + v.y * ny;
			const double dist = vn - pn; // (v - p).n
			if (dist < minDist)
				minDist = dist;
		}
		return minDist;
	}

	static inline double csmdist3(const Polygon& p2, const vec2& p, const vec2& n) {
		assert_eq(p2.n, 3);
		double nx = n.x;
		double ny = n.y;
		double minDist;
		minDist = p2.vs[0].x * nx + p2.vs[0].y * ny;
		minDist = min(minDist, p2.vs[1].x * nx + p2.vs[1].y * ny);
		minDist = min(minDist, p2.vs[2].x * nx + p2.vs[2].y * ny);
		minDist -= p.x * nx + p.y * ny;
		return minDist;
	}

	static inline double csmdist4(const Polygon& p2, const vec2& p, const vec2& n) {
		assert_eq(p2.n, 4);
		double nx = n.x;
		double ny = n.y;
		double minDist;
		minDist = p2.vs[0].x * nx + p2.vs[0].y * ny;
		minDist = min(minDist, p2.vs[1].x * nx + p2.vs[1].y * ny);
		minDist = min(minDist, p2.vs[2].x * nx + p2.vs[2].y * ny);
		minDist = min(minDist, p2.vs[3].x * nx + p2.vs[3].y * ny);
		minDist -= p.x * nx + p.y * ny;
		return minDist;
	}

	static inline double csmdist8(const Polygon& p2, const vec2& p, const vec2& n) {
		assert_eq(p2.n, 8);
		double nx = n.x;
		double ny = n.y;
		double minDist;
		minDist = p2.vs[0].x * nx + p2.vs[0].y * ny;
		minDist = min(minDist, p2.vs[1].x * nx + p2.vs[1].y * ny);
		minDist = min(minDist, p2.vs[2].x * nx + p2.vs[2].y * ny);
		minDist = min(minDist, p2.vs[3].x * nx + p2.vs[3].y * ny);
		minDist = min(minDist, p2.vs[4].x * nx + p2.vs[4].y * ny);
		minDist = min(minDist, p2.vs[5].x * nx + p2.vs[5].y * ny);
		minDist = min(minDist, p2.vs[6].x * nx + p2.vs[6].y * ny);
		minDist = min(minDist, p2.vs[7].x * nx + p2.vs[7].y * ny);
		minDist -= p.x * nx + p.y * ny;
		return minDist;
	}

	pdi computeSeparation(const Polygon& p1, const Polygon& p2) {
		switch (p1.n) {
		case 3:
			switch (p2.n) {
			case 3:
				return sep33(p1, p2);
			case 4:
				return sep34(p1, p2);
			case 8:
				return sep38(p1, p2);
			}
			break;
		case 4:
			switch (p2.n) {
			case 3:
				return sep43(p1, p2);
			case 4:
				return sep44(p1, p2);
			case 8:
				return sep48(p1, p2);
			}
			break;
		case 8:
			switch (p2.n) {
			case 3:
				return sep83(p1, p2);
			case 4:
				return sep84(p1, p2);
			case 8:
				return sep88(p1, p2);
			}
			break;
		}
		fail();

		double minDepth = INF;
		int minIndex = -1;

		const int n1 = p1.n;

		for (int i = 0; i < n1; ++i) {
			const vec2& p = p1.vs[i];
			const vec2& n = p1.ns[i];

			const double minDist = computeSeparationMinDist(p2, p, n);

			const double depth = -minDist;
			if (mineq(minDepth, depth)) {
				minIndex = i;
				if (minDepth < -SLOP)
					break;
			}
		}

		assert_ne(minIndex, -1);
		return {minDepth, minIndex};
	}

	int computeIncidentEdge(const vec2& refNormal, const Polygon& p) {
		int res = -1;
		double minDot = INF;
		rep0(i, p.n) {
			if (mineq(minDot, refNormal.dot(p.ns[i]))) {
				res = i;
			}
		}
		assert_ne(res, -1);
		return res;
	}

	void clipEdge(bool isRef1, vec2 r1, vec2 r2, vec2 i1, vec2 i2, vec2 refNormal) {
		vec2 r1i1 = i1 - r1;
		vec2 r1i2 = i2 - r1;
		vec2 refTangent = refNormal.star();
		{
			double d1 = refTangent.dot(r1i1);
			double d2 = refTangent.dot(r1i2);
			if (d1 > 0 && d2 > 0)
				return;
			if (d1 * d2 < 0) {
				double tt = d1 / (d1 - d2);
				i2 = i1 + (i2 - i1) * tt;
			}
		}
		vec2 r2i1 = i1 - r2;
		vec2 r2i2 = i2 - r2;
		{
			double d1 = refTangent.dot(r2i1);
			double d2 = refTangent.dot(r2i2);
			if (d1 < 0 && d2 < 0)
				return;
			if (d1 * d2 < 0) {
				double tt = d1 / (d1 - d2);
				i1 = i1 + (i2 - i1) * tt;
			}
		}
		double d1 = (r1 - i1).dot(refNormal);
		double d2 = (r1 - i2).dot(refNormal);
		if (d1 > -SLOP) {
			cps.emplace_back(i1 + refNormal * d1, i1, -refNormal, d1);
		}
		if (d2 > -SLOP) {
			cps.emplace_back(i2 + refNormal * d2, i2, -refNormal, d2);
		}
		if (!isRef1) {
			for (auto& cp : cps) {
				swap(cp.p1, cp.p2);
				cp.n = -cp.n;
			}
		}
	}
};

struct Body {
	fast_vector<Polygon, MAX_POLYS> polys;
	Aabb aabb;
	Transform tf;
	vec2 vel;
	double angVel = 0;
	double invM = 1.0;
	double invI = 10.0;
	bool frozen = false;

	Body() {
		rep0(i, MAX_POLYS) {
			polys.emplace_back();
			polys[i].from(getReferencePolygon(i), tf);
		}
	}

	void freeze() {
		frozen = true;
		invM = 0;
		invI = 0;
		vel = {};
		angVel = 0;
	}

	void unfreeze() {
		frozen = false;
		invM = 1.0;
		invI = 10.0;
	}

	void applyForce(const vec2& f, const vec2& rp) {
		tf.ang += rp.cross(f) * invI;
		tf.pos += f * invM;
		tf.update();
	}

	void updateAabb() {
		const int m = (int) polys.size();
		if (m == 0) {
			aabb.clear();
			return;
		}

		double minx = INF;
		double miny = INF;
		double maxx = -INF;
		double maxy = -INF;

		for (int i = 0; i < m; ++i) {
			Polygon& poly = polys[i];
			poly.updateAabb();

			const vec2& pmin = poly.aabb.mins;
			const vec2& pmax = poly.aabb.maxs;

			if (pmin.x < minx)
				minx = pmin.x;
			if (pmin.y < miny)
				miny = pmin.y;
			if (pmax.x > maxx)
				maxx = pmax.x;
			if (pmax.y > maxy)
				maxy = pmax.y;
		}

		aabb.mins = {minx, miny};
		aabb.maxs = {maxx, maxy};
	}

	bool isInside(vec2 p) const {
		if (!aabb.intersects(p))
			return false;
		for (const auto& poly : polys)
			if (poly.isInside(p))
				return true;
		return false;
	}

	void updateAsTree() {
		rep0(i, MAX_POLYS) {
			polys[i].from(getReferencePolygon(i), tf);
		}
		updateAabb();
	}

	void updateAsWall(double size, double thickness) {
		size *= 0.5;
		polys.clear();
		rep0(i, 4) {
			polys.emplace_back();
		}
		polys[0].vs = {{-size - thickness, size + thickness}, {-size, size + thickness},
			{-size, -size - thickness}, {-size - thickness, -size - thickness}};
		polys[1].vs = {{size, size + thickness}, {size + thickness, size + thickness},
			{size + thickness, -size - thickness}, {size, -size - thickness}};
		polys[2].vs = {{-size - thickness, -size}, {size + thickness, -size},
			{size + thickness, -size - thickness}, {-size - thickness, -size - thickness}};
		polys[3].vs = {{-size - thickness, size + thickness}, {size + thickness, size + thickness},
			{size + thickness, size}, {-size - thickness, size}};
		rep0(i, 4) {
			polys[i].computeNormals();
		}
		updateAabb();
	}

private:
	const Polygon& getReferencePolygon(int idx) const {
		static array<Polygon, MAX_POLYS> polys_cache;
		if (polys_cache[idx].n == 0) {
			Polygon poly;
			poly.n = 0;
			for (int vi : INDICES[idx]) {
				poly.vs.push_back(VS[vi]);
			}
			poly.computeNormals();
			polys_cache[idx] = poly;
		}
		return polys_cache[idx];
	}
};

struct ContactSolver {
	inline void solve(double baumgarte, ContactPoint* cps, int count, Body& b1, Body& b2) const noexcept {
		assert(cps != nullptr);
		assert(count >= 1);

		const bool movable1 = (b1.invM != 0.0) || (b1.invI != 0.0);
		const bool movable2 = (b2.invM != 0.0) || (b2.invI != 0.0);

		for (int idx = 0; idx < count; ++idx) {
			ContactPoint& cp = cps[idx];

			cp.updateDepth(b1.tf, b2.tf);

			const vec2 n = cp.n;
			const vec2 rp1 = cp.p1 - b1.tf.pos;
			const vec2 rp2 = cp.p2 - b2.tf.pos;

			const double cn1 = rp1.cross(n);
			const double cn2 = rp2.cross(n);

			const double denom = b1.invM + b2.invM + cn1 * cn1 * b1.invI + cn2 * cn2 * b2.invI;

			if (denom == 0.0)
				continue;

			const double mass = 1.0 / denom;

			const double oldImpulse = cp.impulse;
			double impulse = (cp.depth + SEPARATION) * baumgarte * mass;

			double newImpulse = oldImpulse + impulse;
			if (newImpulse < 0.0)
				newImpulse = 0.0;

			impulse = newImpulse - oldImpulse;
			cp.impulse = newImpulse;

			if (impulse == 0.0)
				continue;

			const double fx = n.x * impulse;
			const double fy = n.y * impulse;

			if (movable1) {
				const double lin1 = b1.invM;
				const double ang1 = b1.invI * cn1; // rp1.cross(n)

				b1.tf.pos.x += fx * lin1;
				b1.tf.pos.y += fy * lin1;
				b1.tf.ang += impulse * ang1;
				b1.tf.update();
			}

			if (movable2) {
				const double lin2 = b2.invM;
				const double ang2 = b2.invI * cn2; // rp2.cross(n)

				b2.tf.pos.x -= fx * lin2;
				b2.tf.pos.y -= fy * lin2;
				b2.tf.ang -= impulse * ang2;
				b2.tf.update();
			}
		}
	}

	struct SingleContactPoint {
		ContactPoint* cp;
		Body* b1;
		Body* b2;
	};

	inline void solve8(float baumgarte, SingleContactPoint scps[8]) const noexcept {
		alignas(32) float px1s[8];
		alignas(32) float py1s[8];
		alignas(32) float s1s[8];
		alignas(32) float c1s[8];
		alignas(32) float px2s[8];
		alignas(32) float py2s[8];
		alignas(32) float s2s[8];
		alignas(32) float c2s[8];
		alignas(32) float cplx1s[8];
		alignas(32) float cply1s[8];
		alignas(32) float cplx2s[8];
		alignas(32) float cply2s[8];
		alignas(32) float nxs[8];
		alignas(32) float nys[8];
		alignas(32) float invM1s[8];
		alignas(32) float invI1s[8];
		alignas(32) float invM2s[8];
		alignas(32) float invI2s[8];
		alignas(32) float impulses[8];
		rep0(i, 8) {
			auto b1 = scps[i].b1;
			auto b2 = scps[i].b2;
			auto cp = scps[i].cp;
			px1s[i] = b1->tf.pos.x;
			py1s[i] = b1->tf.pos.y;
			s1s[i] = b1->tf.s;
			c1s[i] = b1->tf.c;
			px2s[i] = b2->tf.pos.x;
			py2s[i] = b2->tf.pos.y;
			s2s[i] = b2->tf.s;
			c2s[i] = b2->tf.c;
			cplx1s[i] = cp->lp1.x;
			cply1s[i] = cp->lp1.y;
			cplx2s[i] = cp->lp2.x;
			cply2s[i] = cp->lp2.y;
			nxs[i] = cp->n.x;
			nys[i] = cp->n.y;
			invM1s[i] = b1->invM;
			invI1s[i] = b1->invI;
			invM2s[i] = b2->invM;
			invI2s[i] = b2->invI;
			impulses[i] = cp->impulse;
		}
		const __m256 px1 = _mm256_load_ps(px1s);
		const __m256 py1 = _mm256_load_ps(py1s);
		const __m256 s1 = _mm256_load_ps(s1s);
		const __m256 c1 = _mm256_load_ps(c1s);
		const __m256 px2 = _mm256_load_ps(px2s);
		const __m256 py2 = _mm256_load_ps(py2s);
		const __m256 s2 = _mm256_load_ps(s2s);
		const __m256 c2 = _mm256_load_ps(c2s);
		const __m256 cplx1 = _mm256_load_ps(cplx1s);
		const __m256 cply1 = _mm256_load_ps(cply1s);
		const __m256 cplx2 = _mm256_load_ps(cplx2s);
		const __m256 cply2 = _mm256_load_ps(cply2s);
		const __m256 nx = _mm256_load_ps(nxs);
		const __m256 ny = _mm256_load_ps(nys);
		const __m256 invM1 = _mm256_load_ps(invM1s);
		const __m256 invI1 = _mm256_load_ps(invI1s);
		const __m256 invM2 = _mm256_load_ps(invM2s);
		const __m256 invI2 = _mm256_load_ps(invI2s);
		const __m256 oldImpulse = _mm256_load_ps(impulses);

		// updateDepth
		const __m256 tx1 = _mm256_fmsub_ps(c1, cplx1, _mm256_mul_ps(s1, cply1));
		const __m256 ty1 = _mm256_fmadd_ps(s1, cplx1, _mm256_mul_ps(c1, cply1));
		const __m256 p1x = _mm256_add_ps(px1, tx1);
		const __m256 p1y = _mm256_add_ps(py1, ty1);

		const __m256 tx2 = _mm256_fmsub_ps(c2, cplx2, _mm256_mul_ps(s2, cply2));
		const __m256 ty2 = _mm256_fmadd_ps(s2, cplx2, _mm256_mul_ps(c2, cply2));
		const __m256 p2x = _mm256_add_ps(px2, tx2);
		const __m256 p2y = _mm256_add_ps(py2, ty2);

		const __m256 dx = _mm256_sub_ps(p2x, p1x);
		const __m256 dy = _mm256_sub_ps(p2y, p1y);
		const __m256 depth = _mm256_fmadd_ps(dx, nx, _mm256_mul_ps(dy, ny));

		// rp1 = p1 - b1.tf.pos
		const __m256 rp1x = _mm256_sub_ps(p1x, px1);
		const __m256 rp1y = _mm256_sub_ps(p1y, py1);

		// rp2 = p2 - b2.tf.pos
		const __m256 rp2x = _mm256_sub_ps(p2x, px2);
		const __m256 rp2y = _mm256_sub_ps(p2y, py2);

		// cn1 = rp1.cross(n)
		const __m256 cn1 = _mm256_fmsub_ps(rp1x, ny, _mm256_mul_ps(rp1y, nx));

		// cn2 = rp2.cross(n)
		const __m256 cn2 = _mm256_fmsub_ps(rp2x, ny, _mm256_mul_ps(rp2y, nx));

		// denom = b1.invM + b2.invM + cn1 * cn1 * b1.invI + cn2 * cn2 * b2.invI
		const __m256 denom = _mm256_add_ps(_mm256_add_ps(invM1, invM2),
			_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(cn1, cn1), invI1),
				_mm256_mul_ps(_mm256_mul_ps(cn2, cn2), invI2)));

		// mass = 1.0 / denom
		const __m256 mass = _mm256_div_ps(_mm256_set1_ps(1.0), denom);

		// impulse = (depth + SEPARATION) * baumgarte * mass
		const __m256 separation = _mm256_set1_ps(SEPARATION);
		const __m256 baumgarte_v = _mm256_set1_ps(baumgarte);
		__m256 impulse = _mm256_mul_ps(_mm256_mul_ps(_mm256_add_ps(depth, separation), baumgarte_v), mass);

		// newImpulse = oldImpulse + impulse
		__m256 newImpulse = _mm256_add_ps(oldImpulse, impulse);

		// if (newImpulse < 0.0) newImpulse = 0.0
		const __m256 zero = _mm256_setzero_ps();
		newImpulse = _mm256_max_ps(newImpulse, zero);

		// impulse = newImpulse - oldImpulse
		impulse = _mm256_sub_ps(newImpulse, oldImpulse);

		// fx = n.x * impulse, fy = n.y * impulse
		const __m256 fx = _mm256_mul_ps(nx, impulse);
		const __m256 fy = _mm256_mul_ps(ny, impulse);
		// lin1x = fx * b1.invM
		const __m256 lin1x = _mm256_mul_ps(fx, invM1);
		// lin1y = fy * b1.invM
		const __m256 lin1y = _mm256_mul_ps(fy, invM1);
		// ang1 = impulse * b1.invI * cn1
		const __m256 ang1 = _mm256_mul_ps(_mm256_mul_ps(impulse, invI1), cn1);

		// lin2x = fx * b2.invM
		const __m256 lin2x = _mm256_mul_ps(fx, invM2);
		// lin2y = fy * b2.invM
		const __m256 lin2y = _mm256_mul_ps(fy, invM2);
		// ang2 = impulse * b2.invI * cn2
		const __m256 ang2 = _mm256_mul_ps(_mm256_mul_ps(impulse, invI2), cn2);

		// TODO: apply to b1.tf and b2.tf
		alignas(32) float lin1xs[8];
		alignas(32) float lin1ys[8];
		alignas(32) float ang1s[8];
		alignas(32) float lin2xs[8];
		alignas(32) float lin2ys[8];
		alignas(32) float ang2s[8];
		alignas(32) float newImpulses[8];
		_mm256_store_ps(lin1xs, lin1x);
		_mm256_store_ps(lin1ys, lin1y);
		_mm256_store_ps(ang1s, ang1);
		_mm256_store_ps(lin2xs, lin2x);
		_mm256_store_ps(lin2ys, lin2y);
		_mm256_store_ps(ang2s, ang2);
		_mm256_store_ps(newImpulses, newImpulse);
		rep0(i, 8) {
			auto b1 = scps[i].b1;
			auto b2 = scps[i].b2;
			auto cp = scps[i].cp;
			b1->tf.pos.x += lin1xs[i];
			b1->tf.pos.y += lin1ys[i];
			b1->tf.ang += ang1s[i];
			b2->tf.pos.x -= lin2xs[i];
			b2->tf.pos.y -= lin2ys[i];
			b2->tf.ang -= ang2s[i];
			cp->impulse = newImpulses[i];
			if (ang1s[i] != 0.0)
				b1->tf.updatef();
			if (ang2s[i] != 0.0)
				b2->tf.updatef();
		}
	}
};

struct Snapshot {
	double size = INF;
	int saTries = 0;
	int saTriesBest = 0;
	vector<Transform> tfs;
	vector<bool> frozens;
	vector<pair<int, double>> errors;
	vector<int> duals;

	void write(string name, bool writeDuals = false) {
		// keep a backup
		rename(name.c_str(), (name + ".bak").c_str());

		ofstream out(name, ios::out | ios::binary);
		out.write((char*) &size, sizeof(size));
		int n = (int) tfs.size();
		out.write((char*) &n, sizeof(n));
		for (auto& tf : tfs) {
			out.write((char*) &tf.pos.x, sizeof(tf.pos.x));
			out.write((char*) &tf.pos.y, sizeof(tf.pos.y));
			out.write((char*) &tf.ang, sizeof(tf.ang));
		}
		rep0(i, len(frozens)) {
			char f = frozens[i] ? 1 : 0;
			out.write((char*) &f, sizeof(f));
		}
		int m = (int) errors.size();
		out.write((char*) &m, sizeof(m));
		for (auto& e : errors) {
			out.write((char*) &e.first, sizeof(e.first));
			out.write((char*) &e.second, sizeof(e.second));
		}
		out.write((char*) &saTries, sizeof(saTries));
		out.write((char*) &saTriesBest, sizeof(saTriesBest));

		if (!duals.empty() && writeDuals) {
			// write duals
			assert_eq(len(duals), n);
			for (auto d : duals) {
				out.write((char*) &d, sizeof(d));
			}
		}
		out.close();

		// remove backup
		remove((name + ".bak").c_str());
	}

	void read(string name) {
		// try to restore from backup
		ifstream fin((name + ".bak").c_str());
		if (fin.is_open()) {
			fin.close();
			remove(name.c_str());
			rename((name + ".bak").c_str(), name.c_str());
		}

		ifstream in(name, ios::in | ios::binary);
		assert(in.is_open());
		in.read((char*) &size, sizeof(size));
		int n;
		in.read((char*) &n, sizeof(n));
		tfs.resize(n);
		for (auto& tf : tfs) {
			in.read((char*) &tf.pos.x, sizeof(tf.pos.x));
			in.read((char*) &tf.pos.y, sizeof(tf.pos.y));
			in.read((char*) &tf.ang, sizeof(tf.ang));
			tf.update();
		}
		frozens.resize(n);
		rep0(i, n) {
			char f;
			in.read((char*) &f, sizeof(f));
			frozens[i] = (f != 0);
		}
		int m;
		in.read((char*) &m, sizeof(m));
		errors.resize(m);
		for (auto& e : errors) {
			in.read((char*) &e.first, sizeof(e.first));
			in.read((char*) &e.second, sizeof(e.second));
		}
		// read only if exists
		if (in.peek() != EOF) {
			in.read((char*) &saTries, sizeof(saTries));
		} else {
			saTries = 0;
		}
		if (in.peek() != EOF) {
			in.read((char*) &saTriesBest, sizeof(saTriesBest));
		} else {
			saTriesBest = saTries;
		}
		if (in.peek() != EOF) {
			duals.resize(n);
			for (auto& d : duals) {
				in.read((char*) &d, sizeof(d));
			}
		} else {
			duals.clear();
		}
		in.close();
	}
};

struct World {
	vector<Body> bodies;
	double size = 4;
	static constexpr double WALL_THICKNESS = 32;
	double error = INF;
	double baumgarte = 1.0;

	double errorValues[65536];
	fast_iset<65536> errorIndices;

	array<fast_vector<uchar, 16>, 100> grid;

	int saTries = 0;
	int saTriesBest = 0;

	// --- step variables ---

	struct Contact {
		int i;
		int j;
		ContactPoint cps[2];
		uint8_t count = 0;
	};

	vector<Contact> contacts;
	vector<pii> collisionCandidates;
	vector<int> errorToErase;
	vector<Transform> prevTfs;
	vector<uint8_t> bodyTouched;

	Collider collider;
	ContactSolver solver;

	bool symmetric = false;
	vector<int> duals;

	// ----------------------

	World() {
		contacts.reserve(1024);
		collisionCandidates.reserve(1024);
		errorToErase.reserve(256);
		prevTfs.reserve(256);
		bodyTouched.reserve(256);
	}

	void init(int numBodies, rngen& rng) {
		errorIndices.clear();
		bodies.clear();
		symmetric = false;
		duals.clear();
		rep0(i, numBodies + 1) {
			auto& b = bodies.emplace_back();
			if (i == 0) {
				b.updateAsWall(size, WALL_THICKNESS);
				b.freeze();
			} else {
				b.tf = {{rng.next_float(-1, 1), rng.next_float(-1, 1)}, rng.next_float() * TWO_PI};
				b.updateAsTree();
			}
		}
	}

	void unfreezeAll() {
		rep(i, 1, len(bodies)) {
			bodies[i].unfreeze();
		}
	}

	void save(Snapshot& ss) const {
		ss.size = size;
		ss.saTries = saTries;
		ss.saTriesBest = saTriesBest;
		ss.tfs.clear();
		ss.frozens.clear();
		for (auto& b : bodies) {
			ss.tfs.push_back(b.tf);
			ss.frozens.push_back(b.frozen);
		}
		ss.errors.clear();
		for (int index : errorIndices) {
			ss.errors.emplace_back(index, errorValues[index]);
		}
		if (symmetric) {
			ss.duals = duals;
		} else {
			ss.duals.clear();
		}
	}

	void restore(const Snapshot& ss) {
		assert_eq(len(ss.tfs), len(bodies));
		size = ss.size;
		saTries = ss.saTries;
		saTriesBest = ss.saTriesBest;
		rep0(i, len(bodies)) {
			auto& b = bodies[i];
			b.tf = ss.tfs[i];
			if (ss.frozens[i]) {
				b.freeze();
			} else {
				b.unfreeze();
			}
			b.vel = {};
			b.angVel = 0;
		}
		errorIndices.clear();
		for (auto [index, v] : ss.errors) {
			errorIndices.insert(index);
			errorValues[index] = v;
		}
		if (!ss.duals.empty()) {
			symmetric = true;
			duals = ss.duals;
		} else {
			symmetric = false;
			duals.clear();
		}
		updateError();
		sync(true);
	}

	void forceSymmetry() {
		symmetric = true;
		duals.assign(len(bodies), -1);
		assert_eq(len(bodies) % 2, 1); // including wall
		rep(i, 1, len(bodies)) {
			if (duals[i] != -1)
				continue;
			auto& b1 = bodies[i];
			int dualIdx = -1;
			double minError = INF;
			rep(j, i + 1, len(bodies)) {
				if (duals[j] != -1)
					continue;
				auto& b2 = bodies[j];
				double posError = (b1.tf.pos + b2.tf.pos).len();
				double angError = (b1.tf.ang + PI) - b2.tf.ang;
				while (angError > PI)
					angError -= TWO_PI;
				while (angError < -PI)
					angError += TWO_PI;
				angError = abs(angError);
				double totalError = posError + angError;
				if (mineq(minError, totalError)) {
					dualIdx = j;
				}
			}
			if (dualIdx != -1) {
				duals[i] = dualIdx;
				duals[dualIdx] = i;
			}
		}
		// enforce symmetry
		rep(i, 1, len(bodies)) {
			int di = duals[i];
			assert_ne(di, -1);
			if (i < di) {
				continue;
			}
			auto& b1 = bodies[i];
			auto& b2 = bodies[di];
			// pos1 + pos2 = 0 and ang1 + PI = ang2 mod TWO_PI
			vec2 sum = b1.tf.pos + b2.tf.pos;
			vec2 corr = sum * 0.5;
			b1.tf.pos -= corr;
			b2.tf.pos -= corr;
			double diff = b2.tf.ang - (b1.tf.ang + PI);
			while (diff > PI)
				diff -= TWO_PI;
			while (diff < -PI)
				diff += TWO_PI;
			b1.tf.ang += diff * 0.5;
			b2.tf.ang -= diff * 0.5;
			b1.tf.update();
			b2.tf.update();
		}
	}

	void updateError() {
		error = 0;
		for (int index : errorIndices) {
			error += errorValues[index];
		}
	}

	void sync(bool all) {
		rep0(i, len(bodies)) {
			auto& b = bodies[i];
			if (!all && b.frozen && i != 0)
				continue;
			if (i == 0) {
				b.updateAsWall(size, WALL_THICKNESS);
			} else {
				b.updateAsTree();
			}
		}
	}

	bool isTouching(const Body& b1, const Body& b2) {
		const int np1 = (int) b1.polys.size();
		const int np2 = (int) b2.polys.size();
		rep0(pi, np1) {
			auto& p1 = b1.polys[pi];
			rep0(pj, np2) {
				auto& p2 = b2.polys[pj];
				if (!p1.aabb.intersects(p2.aabb))
					continue;
				collider.collide(p1, p2);
				if (!collider.cps.empty()) {
					return true;
				}
			}
		}
		return false;
	}

	void populateCollisionCandidates() {
		collisionCandidates.clear();
		for (auto& cell : grid) {
			cell.clear();
		}
		constexpr double CELL_SIZE = 1.2;
		const double invCell = 1.0 / CELL_SIZE;

		const int nb = (int) bodies.size();

		for (int bi = 1; bi < nb; ++bi) {
			collisionCandidates.emplace_back(0, bi);
		}

		for (int bi = 1; bi < nb; ++bi) {
			auto& b = bodies[bi];
			int gi = (int) std::floor(b.tf.pos.x * invCell) + 5;
			int gj = (int) std::floor(b.tf.pos.y * invCell) + 5;
			gi = clamp(gi, 0, 9);
			gj = clamp(gj, 0, 9);
			int gidx = gi * 10 + gj;
			auto& cell = grid[gidx];

			for (int di = -1; di <= 1; ++di) {
				int ngi = gi + di;
				if (ngi < 0 || ngi >= 10)
					continue;
				for (int dj = -1; dj <= 1; ++dj) {
					int ngj = gj + dj;
					if (ngj < 0 || ngj >= 10)
						continue;
					int ngidx = ngi * 10 + ngj;
					for (int bj : grid[ngidx]) {
						collisionCandidates.emplace_back(bi, bj); // ensure bi > bj
					}
				}
			}
			cell.push_back(bi);
		}
	}

	void validateErrors() {
		rep(i, 1, len(bodies)) {
			Body& b = bodies[i];
			b.tf.update();
			b.updateAsTree();
		}
		double error = 0;
		populateCollisionCandidates();
		for (const pii& p : collisionCandidates) {
			int i = p.first;
			int j = p.second;
			Body& b1 = bodies[i];
			Body& b2 = bodies[j];

			// if (b1.frozen && b2.frozen)
			// 	continue;
			if (!b1.aabb.intersects(b2.aabb))
				continue;

			double pairError = 0.0;

			const int np1 = (int) b1.polys.size();
			const int np2 = (int) b2.polys.size();

			// print aabbs
			// rep0(pi, np1) {
			// 	trace("Body ", i, "-", pi, " AABB: ", b1.polys[pi].aabb.mins, " - ", b1.polys[pi].aabb.maxs);
			// }
			// rep0(pj, np2) {
			// 	trace("Body ", j, "-", pj, " AABB: ", b2.polys[pj].aabb.mins, " - ", b2.polys[pj].aabb.maxs);
			// }

			rep0(pi, np1) {
				Polygon& p1 = b1.polys[pi];
				rep0(pj, np2) {
					Polygon& p2 = b2.polys[pj];
					if (!p1.aabb.intersects(p2.aabb)) {
						// trace("  Polygons do not intersect: (", pi, ", ", pj, ")");
						continue;
					}

					int id1 = i * MAX_POLYS + pi;
					int id2 = j * MAX_POLYS + pj;
					if (id1 > id2)
						std::swap(id1, id2);
					collider.collide(p1, p2);
					if (collider.cps.empty()) {
						// trace("  No collision: (", pi, ", ", pj, ")");
						continue;
					}

					for (const auto& cp : collider.cps) {
						double e = std::max(0.0, cp.depth + EPS);
						pairError += e;
						// trace("  Contact depth: ", cp.depth, " error: ", e, " (", pi, ", ", pj, ")");
					}
				}
			}
			int index = (i << 8) | j;
			assert(errorIndices.contains(index));
			// trace("Pair (", i, ", ", j, ") error: ", pairError, " stored: ", errorValues[index]);
			error += pairError;
		}
		// trace(show(error), " vs ", show(this->error));
		assert_lt(abs(error - this->error), 1e-6);
	}

	void step(rngen& rng, bool noPhysics = false) {
		const int n = len(bodies);
		if (n <= 1)
			return;
		bodies[0].updateAsWall(size, WALL_THICKNESS);

		contacts.clear();

		const double maxVel = 0.01;
		const double maxAngVel = 0.01;
		const double maxVel2 = maxVel * maxVel;

		int numActives = 0;

		rep(i, 1, n) {
			Body& b = bodies[i];

			if (b.invM == 0.0 || noPhysics) {
				b.vel = {};
				b.angVel = 0.0;
				continue;
			}

			numActives++;

			vec2 vel = b.vel * 0.2;
			double v2 = vel.len2();
			if (v2 > maxVel2) {
				vel = vel.normalize() * maxVel;
			}

			double angVel = clamp(b.angVel * 0.2, -maxAngVel, maxAngVel);

			b.tf.pos += vel;
			b.tf.ang += angVel;
			b.tf.update();
			b.updateAsTree();
		}

		errorToErase.clear();
		error = 0.0;

		for (int index : errorIndices) {
			int i = index >> 8;
			int j = index & 0xff;
			if (!bodies[i].frozen || !bodies[j].frozen) {
				errorToErase.push_back(index);
			} else {
				error += errorValues[index];
			}
		}
		for (int index : errorToErase) {
			errorIndices.erase(index);
		}

		populateCollisionCandidates();

		static Collider::Witness witnesses[0x10000] = {};
		// static vector<tuple<int, int, int, int>> toTest;
		// toTest.clear();

		for (const pii& p : collisionCandidates) {
			int i = p.first;
			int j = p.second;
			Body& b1 = bodies[i];
			Body& b2 = bodies[j];

			if (b1.frozen && b2.frozen)
				continue;
			if (!b1.aabb.intersects(b2.aabb))
				continue;

			double pairError = 0.0;

			const int np1 = (int) b1.polys.size();
			const int np2 = (int) b2.polys.size();
			static int hits = 0;
			static int nohits = 0;
			static int prunes = 0;

			// if (rng.next_prob(0.00001)) {
			// 	trace(show(hits, nohits, prunes), ", hit ratio: ", hits / double(hits + nohits + prunes),
			// 		", pruned ratio: ", prunes / double(nohits + prunes));
			// }

			rngen rngHash;
			int numCps = 0;
			bool deep = false;

			rep0(pi, np1) {
				Polygon& p1 = b1.polys[pi];
				rep0(pj, np2) {
					Polygon& p2 = b2.polys[pj];
					if (!p1.aabb.intersects(p2.aabb))
						continue;

					int id1 = i * MAX_POLYS + pi;
					int id2 = j * MAX_POLYS + pj;
					if (id1 > id2)
						std::swap(id1, id2);
					rngHash.seed(id1 * 0x1f1f1f1f ^ id2);
					int hash = rngHash.next_int() & 0xffff;
					auto witness = witnesses[hash];
					if (witness.isValid(p1, p2)) {
						if (collider.testSeparation(p1, p2, witness)) {
							prunes++;
							continue;
						}
					}

					// toTest.emplace_back(i, j, pi, pj);
					witness = collider.collide(p1, p2);
					witnesses[hash] = witness;
					if (collider.cps.empty()) {
						nohits++;
						continue;
					}
					hits++;

					double maxDepth = -INF;
					for (const auto& cp : collider.cps) {
						double e = std::max(0.0, cp.depth + EPS);
						maxeq(maxDepth, e);
						pairError += e;
					}

					if (!noPhysics && !deep) {
						Contact& c = contacts.emplace_back();
						c.i = i;
						c.j = j;
						c.count = len(collider.cps);
						assert_in(c.count, 1, 2);
						rep0(k, c.count) {
							c.cps[k] = collider.cps[k];
						}
						numCps += c.count;
					}

					if (pi == 0 && pj == 0 && maxDepth > 0.1) {
						deep = true;
					}
				}
			}

			int index = (i << 8) | j;
			assert(!errorIndices.contains(index));
			errorIndices.insert(index);
			errorValues[index] = pairError;
			// if (verbose)
			// 	trace("storing Pair (", i, ", ", j, ") error: ", pairError);
			// if (numCps > 0 && numActives < 4 && !noPhysics)
			// 	trace(show(i, j, numCps));
			error += pairError;
		}

		if (error == 0) {
			contacts.clear();
			// clear velocities
			rep(i, 1, n) {
				Body& b = bodies[i];
				b.vel = {};
				b.angVel = 0.0;
			}
			return;
		}

		// int testCounts[10][10] = {};
		// for (auto [i, j, pi, pj] : toTest) {
		// 	int size1 = (int) bodies[i].polys[pi].n;
		// 	int size2 = (int) bodies[j].polys[pj].n;
		// 	if (size1 > size2)
		// 		std::swap(size1, size2);
		// 	testCounts[size1][size2]++;
		// rep(si, 1, 10) {
		// }
		// 	rep(sj, 1, 10) {
		// 		if (testCounts[si][sj] > 0) {
		// 			trace("poly size pair (", si, ", ", sj, "): ", testCounts[si][sj]);
		// 		}
		// 	}
		// }
		// trace("total size: ", len(toTest));

		if (noPhysics)
			return;

		for (Contact& c : contacts) {
			Body& b1 = bodies[c.i];
			Body& b2 = bodies[c.j];
			rep0(k, c.count) {
				c.cps[k].computeLocalPoints(b1.tf, b2.tf);
			}
		}

		prevTfs.resize(n);
		rep0(i, n) {
			prevTfs[i] = bodies[i].tf;
		}

		bodyTouched.assign(n, 0u);
		for (auto& c : contacts) {
			bodyTouched[c.i] = 1;
			bodyTouched[c.j] = 1;
		}

		// create list of SingleContactPoints
		static ContactSolver::SingleContactPoint allScps[65536];
		int scpCount = 0;
		for (auto& c : contacts) {
			rep0(k, c.count) {
				allScps[scpCount].cp = &c.cps[k];
				allScps[scpCount].b1 = &bodies[c.i];
				allScps[scpCount].b2 = &bodies[c.j];
				scpCount++;
			}
		}

		// if (numActives < 4 && !noPhysics)
		// 	trace("total: ", lastScpCount);

		rep0(iter, 4) {
			// shuffle SingleContactPoint order to improve convergence
			static int indices[65536];
			random_permutation(indices, scpCount, rng);

			int idx = 0;
			// process 8 SingleContactPoints at a time using SIMD
			for (; idx + 7 < scpCount; idx += 8) {
				ContactSolver::SingleContactPoint scps[8];
				scps[0] = allScps[indices[idx + 0]];
				scps[1] = allScps[indices[idx + 1]];
				scps[2] = allScps[indices[idx + 2]];
				scps[3] = allScps[indices[idx + 3]];
				scps[4] = allScps[indices[idx + 4]];
				scps[5] = allScps[indices[idx + 5]];
				scps[6] = allScps[indices[idx + 6]];
				scps[7] = allScps[indices[idx + 7]];
				solver.solve8(baumgarte, scps);
			}
			// process remaining SingleContactPoints
			for (; idx < scpCount; idx++) {
				auto& scp = allScps[indices[idx]];
				solver.solve(baumgarte, scp.cp, 1, *scp.b1, *scp.b2);
			}
			if (symmetric) {
				// enforce symmetry
				rep(i, 1, n) {
					int di = duals[i];
					if (di == -1 || i < di) {
						continue;
					}
					auto& b1 = bodies[i];
					auto& b2 = bodies[di];
					// pos1 + pos2 = 0 and ang1 + PI = ang2 mod TWO_PI
					vec2 sum = b1.tf.pos + b2.tf.pos;
					vec2 corr = sum * 0.5;
					b1.tf.pos -= corr;
					b2.tf.pos -= corr;
					double diff = b2.tf.ang - (b1.tf.ang + PI);
					while (diff > PI)
						diff -= TWO_PI;
					while (diff < -PI)
						diff += TWO_PI;
					b1.tf.ang += diff * 0.5;
					b2.tf.ang -= diff * 0.5;
					b1.tf.update();
					b2.tf.update();
				}
			}
		}

		// rep0(iter, 4) {
		// 	// shuffle contact order to improve convergence
		// 	static int indices[65536];
		// 	int m = (int) contacts.size();
		// 	random_permutation(indices, m, rng);

		// 	rep0(idx, m) {
		// 		Contact& c = contacts[indices[idx]];
		// 		solver.solve(baumgarte, c.cps, c.count, bodies[c.i], bodies[c.j]);
		// 		bodyTouched[c.i] = 1u;
		// 		bodyTouched[c.j] = 1u;
		// 	}
		// }

		rep(i, 1, n) {
			Body& b = bodies[i];
			Transform& oldTf = prevTfs[i];

			b.vel = b.tf.pos - oldTf.pos;
			b.angVel = b.tf.ang - oldTf.ang;

			if (bodyTouched[i] && !b.frozen) {
				b.updateAsTree();
			}
		}

		bodies[0].updateAsWall(size, WALL_THICKNESS);
	}

	void writeScore(string name) const {
		ofstream out(name);
		out << fixed << setprecision(20);
		out << size << "\n";
		out.close();
	}

	void writeSolution(string name) const {
		int precision = 20;
		ofstream out(name);
		out << fixed << setprecision(precision);
		out << "id,x,y,deg" << "\n";
		string id = tos(len(bodies) - 1);
		while (len(id) < 3) {
			id = "0" + id;
		}
		rep(i, 1, len(bodies)) {
			auto& b = bodies[i];
			auto tf = b.tf.getOriginalTransform();
			// trace("body ", i, ": ", b.tf, " -> ", tf);
			out << id << "_" << i - 1 << ",";
			out << "s" << tf.pos.x << ",s" << tf.pos.y << ",s" << (tf.ang * 180.0 / PI) << "\n";
		}
		out.close();
	}

	void readSolution(string name) {
		ifstream in(name);
		assert(in.is_open());
		string line;
		getline(in, line); // header
		rep(i, 1, len(bodies)) {
			auto& b = bodies[i];
			getline(in, line);
			stringstream ss(line);
			string id, xs, ys, degs;
			getline(ss, id, ',');
			getline(ss, xs, ',');
			getline(ss, ys, ',');
			getline(ss, degs, ',');
			double x = stod(xs.substr(1));
			double y = stod(ys.substr(1));
			double deg = stod(degs.substr(1));
			Transform originalTf = {{x, y}, deg * PI / 180.0};
			b.tf = originalTf.getTransformedTransform();
			b.tf.update();
			b.updateAsTree();
		}
		in.close();
	}
};

struct Tile {
	struct Group {
		vec2 shift;
		double angle;
	};

	vector<Group> groups;
	vec2 ex;
	vec2 ey;

	void write(string name) const {
		ofstream out(name, ios::out | ios::binary);
		int ng = (int) groups.size();
		out.write((char*) &ng, sizeof(ng));
		for (auto& g : groups) {
			out.write((char*) &g.shift.x, sizeof(g.shift.x));
			out.write((char*) &g.shift.y, sizeof(g.shift.y));
			out.write((char*) &g.angle, sizeof(g.angle));
		}
		out.write((char*) &ex.x, sizeof(ex.x));
		out.write((char*) &ex.y, sizeof(ex.y));
		out.write((char*) &ey.x, sizeof(ey.x));
		out.write((char*) &ey.y, sizeof(ey.y));
		out.close();
	}

	void read(string name) {
		ifstream in(name, ios::in | ios::binary);
		int ng;
		in.read((char*) &ng, sizeof(ng));
		groups.resize(ng);
		for (auto& g : groups) {
			in.read((char*) &g.shift.x, sizeof(g.shift.x));
			in.read((char*) &g.shift.y, sizeof(g.shift.y));
			in.read((char*) &g.angle, sizeof(g.angle));
		}
		in.read((char*) &ex.x, sizeof(ex.x));
		in.read((char*) &ex.y, sizeof(ex.y));
		in.read((char*) &ey.x, sizeof(ey.x));
		in.read((char*) &ey.y, sizeof(ey.y));
		in.close();
	}
};

struct InitialSolver {
	rngen rng;
	World w;
	int n;

	bool symmetric = false;

	struct ScoreInfo {
		double size;
		double error;
	};

	struct Tile {
		Transform tf;
		vec2 shift = {0.5, 0.5};
		vec2 e = {1, 1};
		double skew = 0;

		vec2 margin = {0, 0};

		Transform getTransform(int gi, int i, int j) const {
			assert_in(gi, 0, 1);
			return {e * vec2(j, i) + vec2(0, skew * j) + gi * shift + tf.pos, tf.ang + gi * PI};
		}

		void computeShift() {
			Transform rot = tf;
			rot.pos = {};
			shift = rot * vec2(-(0.15 + SAFE_EPS + margin.x), -0.8 - margin.y - SAFE_EPS);
		}
	};

	struct State {
		// global transform
		Transform tf;
		int symmI = 0;
		int symmJ = 0;
		Tile tile;
	};

	void solve(int nfrom, int nnum, int forceSign = 0) {
		this->n = nfrom;

		rep(n, nfrom, nfrom + nnum) {
			this->n = n;
			auto scoreOf = [&](const ScoreInfo& info, double progress) {
				return info.error > 0 ? info.size + 10 + info.error * exp_interp(10, 10000, progress)
									  : info.size;
			};

			auto randVec = [&](double r) {
				return vec2(rng.next_normal(0, r), rng.next_normal(0, r));
			};

			double scores[3];
			rep0(pass, 3) {
				int numIters = pass < 2 ? 100000 : 1000000;
				// int numIters = 10000;
				const double T_FROM = 0.2;
				const double T_TO = 0.001;
				int numBestUpdate = 0;
				int noHit = 0;
				int angSign;
				switch (pass) {
				case 0:
					angSign = 1;
					break;
				case 1:
					angSign = -1;
					break;
				default:
					trace(scores[0], " vs ", scores[1]);
					angSign = scores[0] < scores[1] ? 1 : -1;
					break;
				}
				trace("angSign: ", angSign);
				if (forceSign != 0 && pass < 2) {
					scores[pass] = forceSign == angSign ? 0 : INF;
					continue;
				}

				State st;
				st.tile.tf.ang = angSign == 1 ? 0.2 : -0.1;
				st.tile.computeShift();
				ScoreInfo scoreInfo = computeScoreInfo(st);
				double score = scoreOf(scoreInfo, 0);

				State bestState = st;
				double bestScore = score;
				ScoreInfo bestScoreInfo = scoreInfo;

				rep0(iter, numIters) {
					double progress = (double) iter / numIters;
					double temp = exp_interp(T_FROM, T_TO, progress);
					double tol = temp * -log(rng.next_float());

					bestScore = scoreOf(bestScoreInfo, progress);
					score = scoreOf(scoreInfo, progress);

					auto tmp = st;
					bool changed = false;
					double sigma = exp_interp(0.2, 0.001, progress);
					double prob = 0.25;

					if (rng.next_prob(prob)) {
						if (symmetric) {
							int i = st.symmI;
							int j = st.symmJ;
							do {
								st.symmI ^= rng.next_prob(0.2);
								st.symmJ ^= rng.next_prob(0.2);
							} while (i == st.symmI && j == st.symmJ);
							changed = true;
						} else {
							double r = rng.next_float() * sigma;
							st.tf.pos += randVec(r);
							if (st.tf.pos.len() > 1) {
								st.tf.pos = tmp.tf.pos;
							} else {
								changed = true;
							}
						}
					}
					if (rng.next_prob(prob)) {
						double r = rng.next_float() * sigma;
						st.tf.ang += rng.next_float(-r, r);
						st.tf.ang = clamp(st.tf.ang, -0.2, 0.2);
						if (rng.next_prob(0.1) && abs(st.tf.ang) < 1e-3)
							st.tf.ang = 0;
						st.tf.update();
						changed = true;
					}
					if (rng.next_prob(prob)) {
						double r = rng.next_float() * sigma;
						st.tile.tf.ang += rng.next_float(-r, r);
						if (angSign == 1) {
							st.tile.tf.ang = clamp(st.tile.tf.ang, 0.2, 0.6);
						} else {
							st.tile.tf.ang = clamp(st.tile.tf.ang, -0.4, -0.1);
						}
						st.tile.tf.update();
						st.tile.computeShift();
						changed = true;
					}
					// if (rng.next_prob(prob)) {
					// 	st.tile.shift += randVec(rng.next_float() * sigma);
					// 	changed = true;
					// }
					if (rng.next_prob(prob)) {
						st.tile.margin += randVec(rng.next_float() * sigma);
						st.tile.margin = st.tile.margin.clamp({}, {0.1, 0.2});
						st.tile.computeShift();
						changed = true;
					}
					if (rng.next_prob(prob)) {
						double r = rng.next_float() * sigma;
						st.tile.e.x += rng.next_float(-r, r);
						changed = true;
					}
					if (rng.next_prob(prob)) {
						double r = rng.next_float() * sigma;
						st.tile.e.y += rng.next_float(-r, r);
						changed = true;
					}
					if (rng.next_prob(prob)) {
						double r = rng.next_float() * sigma;
						st.tile.skew += rng.next_float(-r, r);
						st.tile.skew = clamp(st.tile.skew, -0.3, 0.3);
						if (rng.next_prob(0.1) && abs(st.tile.skew) < 1e-3)
							st.tile.skew = 0;
						changed = true;
					}

					if (symmetric && changed) {
						auto p1 = (st.tf * st.tile.getTransform(0, 0, 0)).pos;
						auto p2 = (st.tf * st.tile.getTransform(1, st.symmI, st.symmJ)).pos;
						auto mid = (p1 + p2) * 0.5;
						st.tf.pos += -mid;
						st.tf.update();
					}

					if (!changed)
						continue;
					if (!isValid(st.tile)) {
						st = tmp;
						continue;
					}
					auto newScoreInfo = computeScoreInfo(st);
					double newScore = scoreOf(newScoreInfo, progress);
					if (newScore > score + tol) {
						st = tmp;
						if (++noHit > 0.05 * numIters) {
							trace("stuck");
							st = bestState;
							scoreInfo = bestScoreInfo;
							score = bestScore;
							noHit = 0;
						}
						continue;
					}
					scoreInfo = newScoreInfo;
					score = newScore;
					if (mineq(bestScore, score)) {
						noHit = 0;
						bestState = st;
						bestScoreInfo = scoreInfo;
						numBestUpdate++;
						trace(show(bestScore, iter, temp, pass, angSign));
					}
				}
				double finalScore = scoreOf(bestScoreInfo, 1);
				trace("pass ", pass, " score: ", finalScore);
				scores[pass] = finalScore;

				if (pass == 2) {
					st = bestState;
					scoreInfo = bestScoreInfo;
					writeSolution(st);
				}
			}
		}
	}

	void writeSolution(const State& st) {
		trace("writing solution...");
		// assert_eq(w.error, 0);
		World w;
		w.size = 10;
		w.init(n, rng);
		static vector<Transform> tfs;
		tfs.clear();
		populateTransforms(st, tfs);
		Snapshot ss;
		auto [mins, maxs] = filterTransforms(tfs, n);
		auto median = (mins + maxs) * 0.5;
		w.size = max(maxs.x - mins.x, maxs.y - mins.y) + SAFE_EPS;
		rep0(i, n) {
			auto& b = w.bodies[i + 1];
			b.tf = tfs[i];
			b.tf.pos -= median;
			b.updateAsTree();
		}
		w.step(rng, true);
		assert_eq(w.error, 0);

		w.save(ss);
		ss.write("out/" + tos(n) + "i.ss");
	}

	bool isValid(const Tile& tile) {
		double det = tile.e.x * tile.e.y;
		return abs(det) > 0.2 * 2;
	}

	double computeTileError(const Tile& tile) {
		int numBodiesPerGroup = 6;
		if (len(w.bodies) - 1 != 2 * numBodiesPerGroup) {
			w.init(2 * numBodiesPerGroup, rng);
		}
		w.size = 10; // make it large enough
		int idx = 0;
		rep0(gi, 2) {
			rep(i, 0, 2) {
				rep(j, 0, 3) {
					auto& b = w.bodies[++idx];
					b.tf = tile.getTransform(gi, i, j);
					b.updateAsTree();
				}
			}
		}
		w.step(rng, true);
		return w.error;
	}

	void populateTransforms(const State& st, vector<Transform>& outTfs) {
		rep0(gi, 2) {
			int r = 7;
			auto tf00 = st.tile.getTransform(gi, 0, 0);
			auto tf01 = st.tile.getTransform(gi, 0, 1);
			auto tf10 = st.tile.getTransform(gi, 1, 0);
			vec2 ei = tf10.pos - tf00.pos;
			vec2 ej = tf01.pos - tf00.pos;
			rep(i, -r, r + 1) {
				rep(j, -r, r + 1) {
					auto tf = tf00;
					tf.pos += ei * (i + gi) + ej * j;
					tf = st.tf * tf;
					// auto tf = st.tf * st.tile.getTransform(gi, i + gi, j);
					outTfs.push_back(tf);
				}
			}
		}
	}

	void populateTransforms(const State& st, vector<Transform>& outTfs, int rows, int cols) {
		rep0(gi, 2) {
			rep(i, 0, rows) {
				rep(j, 0, (cols + gi) / 2) {
					auto tf = st.tf * st.tile.getTransform(gi, i + gi, j);
					outTfs.push_back(tf);
				}
			}
		}
	}

	Aabb filterTransforms(vector<Transform>& tfs, int num) {
		fast_vector<double, 8> angles;
		fast_vector<Aabb, 8> aabbs;
		angles.clear();
		aabbs.clear();
		for (auto& tf : tfs) {
			double ang = tf.ang;
			int index = -1;
			rep0(i, len(angles)) {
				if (angles[i] == ang) {
					index = i;
					break;
				}
			}
			if (index == -1) {
				angles.push_back(ang);
				static Body b;
				b.tf.ang = ang;
				b.tf.update();
				b.updateAsTree();
				aabbs.push_back(b.aabb);
			}
		}
		auto getAabb = [&](const Transform& tf) {
			int index = -1;
			rep0(i, len(angles)) {
				double diff = angles[i] - tf.ang;
				while (diff > PI)
					diff -= TWO_PI;
				while (diff < -PI)
					diff += TWO_PI;
				if (abs(diff) < EPS) {
					index = i;
					break;
				}
			}
			assert_ne(index, -1);
			auto res = aabbs[index];
			res.mins += tf.pos;
			res.maxs += tf.pos;
			if (symmetric) {
				res.mins = res.mins.min(-res.maxs);
				res.maxs = res.maxs.max(-res.mins);
			}
			return res;
		};
		if (symmetric) {
			assert_eq(num % 2, 0);
			static vector<Transform> filtered;
			filtered.clear();
			for (auto& tf : tfs) {
				vec2 p = tf.pos;
				if (p.x > 0 || (p.x == 0 && p.y > 0)) {
					filtered.push_back(tf);
				}
			}
			tfs.swap(filtered);
			num /= 2;
		}
		if (len(tfs) > num) {
			static vector<pair<double, int>> minRs;
			minRs.clear();

			rep0(ti, len(tfs)) {
				auto& tf = tfs[ti];
				Aabb aabb = getAabb(tf);
				double m = max(abs(aabb.mins.x), abs(aabb.mins.y));
				maxeq(m, max(abs(aabb.maxs.x), abs(aabb.maxs.y)));
				minRs.emplace_back(m, ti);
			}
			nth_element(minRs.begin(), minRs.begin() + num, minRs.end(), [](const auto& a, const auto& b) {
				return a.first < b.first;
			});
			minRs.resize(num);

			static vector<Transform> filtered;
			filtered.clear();
			for (auto& p : minRs) {
				filtered.push_back(tfs[p.second]);
			}
			tfs.swap(filtered);
		}
		if (symmetric) {
			// add the mirrored ones
			assert_eq(len(tfs), num);
			rep0(i, num) {
				auto tf = tfs[i];
				tf.pos = -tf.pos;
				tf.ang += PI;
				tf.update();
				tfs.push_back(tf);
			}
		}

		vec2 mins = {INF, INF};
		vec2 maxs = {-INF, -INF};
		for (auto& tf : tfs) {
			Aabb aabb = getAabb(tf);
			mins = mins.min(aabb.mins);
			maxs = maxs.max(aabb.maxs);
		}
		return {mins, maxs};
	}

	ScoreInfo computeScoreInfo(const State& st) {
		double error = computeTileError(st.tile);
		static vector<Transform> tfs;
		tfs.clear();
		populateTransforms(st, tfs);
		auto [mins, maxs] = filterTransforms(tfs, n);

		double size = max(maxs.x - mins.x, maxs.y - mins.y);
		return {size, error};
	}
};

string snapshotName(int n, int mode) {
	if (mode == 4) {
		return "symm/" + tos(n) + ".ss";
	} else {
		return "tmp/" + tos(n) + "-" + tos(mode) + ".ss";
	}
}

string bestSnapshotName(int n) {
	return "out/" + tos(n) + ".best.ss";
}

string bestSizeName(int n) {
	return "out/" + tos(n) + ".txt";
}

string bestSolutionName(int n) {
	return "out/" + tos(n) + ".csv";
}

bool snapshotExists(int n, int mode) {
	ifstream in(snapshotName(n, mode));
	bool exists = in.is_open();
	in.close();
	return exists;
}

double readCurrentBestSize(int n) {
	ifstream in(bestSizeName(n));
	if (in.is_open()) {
		double size;
		in >> size;
		in.close();
		return size;
	} else {
		return INF;
	}
}

double readCurrentSymmetricBestSize(int n) {
	double size = INF;
	if (n % 2 == 0) {
		Snapshot symBest;
		if (snapshotExists(n, 4)) {
			symBest.read(snapshotName(n, 4));
			size = symBest.size;
		}
	}
	return size;
}

void diffuse(World& w, rngen& rng, int maxIter = INF, bool verbose = false) {
	if (verbose)
		trace("diffusing...");
	double minError = INF;
	double maxError = 0;
	int ngCount = 0;
	double expectedDecrease = 1;
	vector<double> errors;
	int dirChange = 0;
	int maxCount = 0;
	rep0(iter, 20) {
		w.step(rng);
		if (w.error == 0)
			return;
	}
	w.step(rng, true);
	Snapshot best;
	rep0(iter, maxIter) {
		rep0(_, 10) {
			w.step(rng);
			if (w.error == 0)
				return;
		}
		w.step(rng, true);
		errors.push_back(w.error);
		if (len(errors) >= 3) {
			double e1 = errors[len(errors) - 1];
			double e2 = errors[len(errors) - 2];
			double e3 = errors[len(errors) - 3];
			if (e2 < e3 * 0.995 && e1 > e2 / 0.995) {
				if (++dirChange == 6) {
					if (minError > 1e-6) {
						if (verbose)
							trace("  early stop due to oscillation: ", show(iter, errors));
						break;
					}
				}
			}
		}
		expectedDecrease *= 0.9999;
		if (iter % 10 == 0 && verbose)
			trace("  error: ", w.error, " ", show(iter, ngCount));
		if (w.error == 0) {
			if (verbose)
				trace("done.");
			break;
		}
		if (maxeq(maxError, w.error)) {
			ngCount = 0;
		}
		if (w.error > minError * expectedDecrease) {
			if (++ngCount >= 20) {
				if (verbose)
					trace("  can't diffuse further");
				break;
			}
			maxeq(maxCount, ngCount);
		} else {
			ngCount = 0;
			expectedDecrease = 1;
		}
		mineq(minError, w.error);
	}
}

void diffuseAll(World& w, rngen& rng, int maxIter = INF, bool verbose = false) {
	static vector<int> unfrozens;
	unfrozens.clear();
	rep(i, 1, len(w.bodies)) {
		auto& b = w.bodies[i];
		if (b.frozen) {
			b.unfreeze();
			unfrozens.push_back(i);
		}
	}
	diffuse(w, rng, maxIter, verbose);
	for (int i : unfrozens) {
		w.bodies[i].freeze();
	}
}

void compress(World& w, rngen& rng, int mode, double scale, int maxTrials = 20) {
	assert_lt(scale, 1);
	int n = len(w.bodies) - 1;
	assert_eq(w.error, 0);
	string prefix = "n=" + tos(n) + ":" + tos(mode) + " ";
	trace(prefix, "compress scale=", scale);

	double currentBest = readCurrentBestSize(n);

	Snapshot best;
	w.save(best);
	Snapshot ss = best;
	while (true) {
		w.size *= scale;
		diffuse(w, rng);
		w.save(ss);
		int actualTrials = maxTrials * (w.size < currentBest ? 3 : 1);
		rep0(trials, actualTrials) {
			if (w.error == 0)
				break;
			double oldError = w.error;
			int numPerturb = rng.next_int(1, 3);
			rep0(t, numPerturb) {
				int i = rng.next_int(1, len(w.bodies) - 1);
				w.bodies[i].tf.ang += rng.next_float(-0.01, 0.01);
				w.bodies[i].tf.pos += vec2{rng.next_float(-0.01, 0.01), rng.next_float(-0.01, 0.01)};
				w.bodies[i].tf.update();
			}
			diffuse(w, rng);
			if (w.error < oldError) {
				trace(prefix, "  error: ", oldError, " -> ", w.error, " at trial ", trials);
				w.save(ss);
			} else {
				w.restore(ss);
			}
		}
		if (w.error > 0) {
			w.restore(best);
			trace(prefix, "final size: ", best.size);
			break;
		}
		w.save(best);
		trace(prefix, "successfully compressed to ", w.size, " (diff: ", currentBest - w.size, ")");
	}
}

void expand(World& w, rngen& rng, int mode, double scale, double maxSize) {
	assert_gt(scale, 1);
	int n = len(w.bodies) - 1;
	assert_gt(w.error, 0);
	string prefix = "n=" + tos(n) + ":" + tos(mode) + " ";
	trace(prefix, "expand scale=", scale);
	Snapshot ss;
	while (true) {
		w.size *= scale;
		diffuse(w, rng);
		w.save(ss);
		if (w.error == 0 || w.size >= maxSize) {
			trace(prefix, "final size: ", w.size);
			break;
		}
		trace(prefix, "expanded to ", w.size, " (error: ", w.error, ")");
	}
}

void populateEmptyPoints(const World& w, vector<vec2>& emptyPoints) {
	constexpr int DIVS = 200;

	double extent = w.size * 0.5;

	double step = w.size / DIVS;
	rep0(gy, DIVS) {
		rep0(gx, DIVS) {
			vec2 p = {-extent + gx * step + step * 0.5, -extent + gy * step + step * 0.5};

			bool insideAnyTree = false;
			rep(i, 1, len(w.bodies)) {
				const auto& body = w.bodies[i];
				if (body.isInside(p)) {
					insideAnyTree = true;
					break;
				}
			}

			if (!insideAnyTree) {
				rep(di, -1, 2) {
					rep(dj, -1, 2) {
						vec2 mp = p;
						if (di == -1)
							mp.x = -mp.x + w.size;
						else if (di == 1)
							mp.x = -mp.x - w.size;
						if (dj == -1)
							mp.y = -mp.y + w.size;
						else if (dj == 1)
							mp.y = -mp.y - w.size;
						double min = -extent - 1;
						double max = extent + 1;
						if (mp.x > min && mp.x < max && mp.y > min && mp.y < max) {
							emptyPoints.push_back(mp);
						}
					}
				}
			}
		}
	}
}

Snapshot fixFromNext(int n, int mode, rngen& rng) {
	assert_in(n, 1, 199);

	// fix from the next best snapshot
	Snapshot ss;
	bool symmetric = mode == 5;
	int nextN = symmetric ? n + 2 : n + 1;
	if (symmetric) {
		ss.read(snapshotName(nextN, 4));
	} else {
		ss.read(bestSnapshotName(nextN));
	}

	// compute which body to delete
	int deleteIndex = -1;
	double bestScore = INF;
	Snapshot best;

	double scale = 0.9999;
	static World w;
	w.init(nextN, rng);
	w.restore(ss);
	w.unfreezeAll();
	if (symmetric) {
		w.forceSymmetry();
	}
	w.step(rng);
	diffuse(w, rng);
	while (w.error > 0) {
		trace("n=", n, " initial error=", w.error, ", diffusing more...");
		w.size /= scale;
		diffuse(w, rng);
	}
	w.save(ss);
	trace("n=", n, " initial size=", w.size);

	vector<vec2> emptyPoints;
	populateEmptyPoints(w, emptyPoints);
	vector<pdi> cands;
	rep(i, 1, len(w.bodies)) {
		auto pos = w.bodies[i].tf.pos;
		if (symmetric && pos.x < 0)
			continue;
		int numClose = 0;
		constexpr double R2 = 0.6 * 0.6;
		for (auto& ep : emptyPoints) {
			if ((ep - pos).len2() < R2) {
				numClose++;
			}
		}
		cands.push_back({numClose * rng.next_float(0.9, 1.1), i});
	}
	ranges::sort(cands, greater<>());
	int numToTry = min(len(cands), max(20, (int) (4 * sqrt(n))));
	cands.resize(numToTry);

	for (auto [_, i] : cands) {
		w.init(nextN, rng);
		w.restore(ss);
		if (symmetric) {
			int j = w.duals[i];
			assert_ne(j, -1);
			w.bodies.erase(w.bodies.begin() + max(i, j));
			w.bodies.erase(w.bodies.begin() + min(i, j));
			w.forceSymmetry();
		} else {
			w.bodies.erase(w.bodies.begin() + i);
		}
		w.step(rng);
		diffuse(w, rng);
		assert_eq(w.error, 0);
		w.size /= scale;
		compress(w, rng, mode, scale, 3);
		double score = w.size * rng.next_float(0.9995, 1.0005);
		if (mineq(bestScore, score)) {
			trace("n=", n, " deleting body ", i, " leads to score ", score, " (best so far)");
			w.save(best);
			deleteIndex = i;
		}
	}
	assert_ne(deleteIndex, -1);

	trace("n=", n, " deleting body ", deleteIndex, " leads to best score ", bestScore);
	best.saTries = 0;
	best.saTriesBest = 0;
	return best;
}

Snapshot fixFromPrev(int n, int mode, double maxSize, rngen& rng) {
	assert_in(n, 2, 200);

	// fix from the previous best snapshot
	Snapshot ss;
	bool symmetric = mode == 5;
	int prevN = symmetric ? n - 2 : n - 1;
	if (symmetric) {
		ss.read(snapshotName(prevN, 4));
	} else {
		ss.read(bestSnapshotName(prevN));
	}

	// compute which body to duplicate
	double bestScore = maxSize;
	Snapshot best;

	double scale = 0.999;
	static World w;
	w.init(prevN, rng);
	w.restore(ss);
	w.unfreezeAll();
	if (symmetric) {
		w.forceSymmetry();
	}
	w.step(rng);
	diffuse(w, rng);
	while (w.error > 0) {
		trace("n=", n, " initial error=", w.error, ", expanding more...");
		w.size /= scale;
		diffuse(w, rng);
	}
	w.save(ss);
	trace("n=", n, " initial size=", w.size);
	vector<vec2> emptyPoints;
	populateEmptyPoints(w, emptyPoints);

	vector<pair<int, Transform>> cands;
	double extent = w.size * 0.5;
	rep0(iter, 10000) {
		Transform tf;
		Body b;
		do {
			tf.pos = random_pick(emptyPoints, rng);
			tf.ang = rng.next_float() * TWO_PI;
			tf.update();
			b.tf = tf;
			b.updateAsTree();
		} while (b.aabb.mins.x < -extent || b.aabb.maxs.x > extent || b.aabb.mins.y < -extent ||
			b.aabb.maxs.y > extent || (symmetric && tf.pos.x < 0));
		int numClose = 0;
		for (vec2 ep : emptyPoints) {
			if (b.isInside(ep)) {
				numClose++;
			}
		}
		cands.push_back({numClose, tf});
	}
	int numToTry = 20;
	ranges::sort(cands, [](const auto& a, const auto& b) {
		return a.first > b.first;
	});
	vector<vec2> tried;
	rep0(i, len(cands)) {
		auto tf = cands[i].second;
		vec2 pos = tf.pos;
		bool skip = false;
		constexpr double R2 = 0.2 * 0.2;
		for (auto& t : tried) {
			if ((t - pos).len2() < R2) {
				skip = true;
				break;
			}
		}
		if (skip)
			continue;
		w.init(prevN, rng);
		w.restore(ss);
		assert_eq(w.error, 0);
		{
			Body b;
			b.tf = tf;
			b.updateAsTree();
			w.bodies.push_back(b);
		}
		if (symmetric) {
			Body b;
			b.tf = tf;
			b.tf.pos = -b.tf.pos;
			b.tf.ang += PI;
			b.tf.update();
			b.updateAsTree();
			w.bodies.push_back(b);
			w.forceSymmetry();
		}
		w.size /= scale;

		w.step(rng);
		diffuse(w, rng);
		expand(w, rng, mode, 1 / scale, bestScore);
		if (w.error == 0) {
			double score = w.size * rng.next_float(0.9995, 1.0005);
			if (mineq(bestScore, score)) {
				trace("n=", n, " tf ", tf, " leads to score ", score, " (best so far)");
				assert_eq(w.error, 0);
				assert_eq(w.symmetric, symmetric);
				w.save(best);
			}
		}
		tried.push_back(pos);
		if (len(tried) == numToTry)
			break;
	}
	if (bestScore == INF) {
		Snapshot empty;
		return empty;
	}
	trace("best score: ", bestScore);
	best.saTries = 0;
	best.saTriesBest = 0;
	return best;
}

void fix(int n, int mode, rngen& rng, int forceSign = 0) {
	// check if snapshot exists
	string name = snapshotName(n, mode);
	ifstream ssin(name);
	if (!ssin.is_open()) {
		trace("snapshot for n=", n, " not found. try fixing...");
		if (mode == 5) {
			if (!snapshotExists(n - 2, 4)) {
				forceSign = 1;
			} else if (!snapshotExists(n + 2, 4)) {
				forceSign = -1;
			}
		} else {
			if (n == 1) {
				forceSign = 1;
			} else if (n == 200) {
				forceSign = -1;
			}
		}
		if (forceSign == 0) {
			assert_gt(n, 1);
			assert_lt(n, 200);
			// consider both directions
			Snapshot next = fixFromNext(n, mode, rng);
			Snapshot prev = fixFromPrev(n, mode, next.size, rng);
			if (prev.size < next.size) {
				trace("using prev snapshot for n=", n);
				prev.write(name);
			} else {
				trace("using next snapshot for n=", n);
				next.write(name);
			}
		} else if (forceSign < 0) {
			assert_gt(n, 1);
			// consider previous only
			Snapshot prev = fixFromPrev(n, mode, INF, rng);
			trace("using prev snapshot for n=", n);
			prev.write(name);
		} else {
			assert_gt(forceSign, 0);
			assert_lt(n, 200);
			// consider next only
			Snapshot next = fixFromNext(n, mode, rng);
			trace("using next snapshot for n=", n);
			next.write(name);
		}
	}
}

void writeSolution(World& w, int mode) {
	assert_eq(w.error, 0);
	int n = len(w.bodies) - 1;
	trace("new best size for n=", n, ": ", w.size);

	double prevBest = readCurrentBestSize(n);
	assert_le(w.size, prevBest) << "diff: " << prevBest - w.size;

	string text = "best " + tos(mode) + " " + tos(w.size) + " (diff: " + tos(prevBest - w.size) + ")";

	w.writeScore(bestSizeName(n));
	w.writeSolution(bestSolutionName(n));
	Snapshot ss;
	w.save(ss);
	ss.write(bestSnapshotName(n));
	trace("running command...");
	string cmd = "python score_cli.py " + bestSolutionName(n) + " --save-visuals imgs/{group}.png 1>&2";
	int ret = system(cmd.c_str());
	assert_eq(ret, 0);
}

struct Annealer {
	World w;
	int id;
	int origId;
	double temp = 0;

	int accepted = 0;
	int total = 0;
	int iter = 0;

	vector<vector<int>> groups;

	Annealer(int id) : id(id), origId(id) {
	}

	void initialize(const Snapshot& ss, rngen& rng) {
		int n = len(ss.tfs) - 1;
		w.init(n, rng);
		w.restore(ss);
		// w.validateErrors();
		iter = 0;
		updateGroups(16, rng);
	}

	void stepSa(int mode, rngen& rng) {
		int n = len(w.bodies) - 1;
		string prefix = "n=" + tos(n) + ":" + tos(mode) + " id=" + tos(id) + " sa=" + tos(w.saTries) + " ";
		double tol = temp * -log(rng.next_float());
		total++;
		iter++;
		w.saTries++;
		w.saTriesBest++;

		if (w.saTries % 100 == 0) {
			updateGroups(16, rng);
		}

		if (tryTransition(tol, rng)) {
			accepted++;
		} else {
			// if (noHit > 2000) {
			// 	trace("stuck");
			// 	w.restore(best);
			// 	noHit = 0;
			// 	updateGroups(10, rng);
			// }
		}
	}

private:
	void updateGroups(int numGroups, rngen& rng) {
		int n = len(w.bodies) - 1;
		auto centers = pickCenters(numGroups, rng);
		groups.clear();
		for (vec2 center : centers) {
			vector<pdi> sorted;
			rep(i, 1, len(w.bodies)) {
				auto& b = w.bodies[i];
				vec2 c = b.tf.pos - center;
				double d = c.len2() * rng.next_float(0.9, 1.1);
				sorted.push_back({d, i});
			}
			ranges::sort(sorted);
			int numToMove = min(n, rng.next_int(8, 16));
			auto& group = groups.emplace_back();
			rep0(i, numToMove) {
				group.push_back(sorted[i].second);
			}
		}
	}

	void tryTransition2(rngen& rng) {
		Snapshot ss;
		w.save(ss);
		// static int counts[6] = {};
		while (true) {
			double x = rng.next_float();
			double y = rng.next_float();
			// x = 1 - x * x;
			// y = 1 - y * y;
			if (rng.next_prob(0.5))
				x = -x;
			if (rng.next_prob(0.5))
				y = -y;
			vec2 c(x * w.size * 0.5, y * w.size * 0.5);
			double r = 0.15;
			vector<int> selected;
			rep(i, 1, len(w.bodies)) {
				auto& b = w.bodies[i];
				static Polygon outline;
				outline.from(VS, b.tf);
				for (auto v : outline.vs) {
					if ((v - c).len2() < r * r) {
						selected.push_back(i);
						break;
					}
				}
			}
			if (w.symmetric) {
				bool ng = false;
				for (int i : selected) {
					if (w.duals[i] == -1)
						continue;
					if (ranges::count(selected, w.duals[i])) {
						ng = true;
						break;
					}
				}
				if (ng)
					continue;
			}
			int numSelected = len(selected);
			// counts[numSelected]++;
			// if (rng.next_prob(0.001)) {
			// 	trace(counts);
			// }
			if (numSelected < 2 || numSelected > 3)
				continue;
			// check if a group that contains all selected bodies exists
			static vector<int> cands;
			cands.clear();
			rep0(gi, len(groups)) {
				bool containsAll = true;
				for (int i : selected) {
					if (!ranges::count(groups[gi], i)) {
						if (w.symmetric && ranges::count(groups[gi], w.duals[i])) {
							continue;
						}
						containsAll = false;
						break;
					}
				}
				if (containsAll) {
					cands.push_back(gi);
				}
			}
			if (cands.empty())
				continue;
			int group = random_pick(cands, rng);
			rep(i, 1, len(w.bodies)) {
				w.bodies[i].freeze();
			}
			for (int i : selected) {
				w.bodies[i].unfreeze();
				if (w.symmetric) {
					int j = w.duals[i];
					assert_ne(j, -1);
					w.bodies[j].unfreeze();
				}
			}
			// perturb them
			vector<Transform> bestTfs;
			double oldError = w.error;
			double minError = INF;
			rep0(iter, 16) {
				for (int i : selected) {
					auto& b = w.bodies[i];
					{
						double r = 0.1;
						b.tf.pos += vec2{rng.next_float(-r, r), rng.next_float(-r, r)};
					}
					{
						double r = 0.5;
						b.tf.ang += rng.next_float(-r, r);
						if (rng.next_prob(0.5)) {
							b.tf.ang += TWO_PI / rng.next_int(2, 4);
						}
					}
					b.tf.update();
					b.updateAsTree();
				}
				if (w.symmetric) {
					for (int i : selected) {
						int j = w.duals[i];
						assert_ne(j, -1);
						auto& bi = w.bodies[i];
						auto& bj = w.bodies[j];
						bj.tf = bi.tf.dual();
					}
				}

				w.step(rng);
				w.step(rng, true);
				if (mineq(minError, w.error)) {
					// trace(show(minError, iter));
					bestTfs.clear();
					for (int i : selected) {
						bestTfs.push_back(w.bodies[i].tf);
					}
				} else {
					rep0(i, len(selected)) {
						int id = selected[i];
						w.bodies[id].tf = bestTfs[i];
						w.bodies[id].updateAsTree();
					}
					if (w.symmetric) {
						for (int i : selected) {
							int j = w.duals[i];
							assert_ne(j, -1);
							w.bodies[j].tf = w.bodies[i].tf.dual();
							w.bodies[j].updateAsTree();
						}
					}
				}
			}
			bool oob = false;
			rep0(i, len(selected)) {
				int id = selected[i];
				w.bodies[id].tf = bestTfs[i];
				if (w.bodies[id].tf.pos.x < -w.size * 0.5 || w.bodies[id].tf.pos.x > w.size * 0.5 ||
					w.bodies[id].tf.pos.y < -w.size * 0.5 || w.bodies[id].tf.pos.y > w.size * 0.5) {
					// out of bounds
					oob = true;
					break;
				}
				w.bodies[id].updateAsTree();
			}
			if (oob) {
				w.restore(ss);
				continue;
			}
			// unfreeze all bodies in the group
			for (int i : groups[group]) {
				w.bodies[i].unfreeze();
				if (w.symmetric) {
					int j = w.duals[i];
					assert_ne(j, -1);
					w.bodies[j].unfreeze();
				}
			}
			rep0(iter, 3) {
				w.step(rng);
			}
			w.step(rng, true);
			if (w.error > oldError + 1.0) {
				w.restore(ss);
				continue;
			}
			return;
		}
		return;
	}

	bool tryTransition(double tol, rngen& rng) {

		int n = len(w.bodies) - 1;

		rep0(i, n) {
			assert(!w.bodies[i + 1].frozen);
		}

		Snapshot before;
		w.save(before);
		// w.validateErrors();

		double oldError = w.error;

		if (rng.next_prob(0.9) || w.symmetric) {
			tryTransition2(rng);
		} else {
			auto& group = random_pick(groups, rng);

			while (true) {
				rep0(i, n) {
					w.bodies[i + 1].freeze();
				}
				for (int i : group) {
					w.bodies[i].unfreeze();
				}

				bool forceConnected = rng.next_prob(0.5);
				int numPerturbs = rng.next_int(1, 4);
				int gn = len(group);
				set<int> perturbed;
				perturbed.insert(rng.next_int(gn));
				rep0(iter, 1000) {
					if (len(perturbed) >= numPerturbs)
						break;
					int i = rng.next_int(gn);
					if (forceConnected) {
						// ensure connected to existing perturbed
						if (!perturbed.contains(i)) {
							for (int j : perturbed) {
								if (w.isTouching(w.bodies[group[i]], w.bodies[group[j]])) {
									perturbed.insert(i);
									break;
								}
							}
						}
					} else {
						perturbed.insert(i);
					}
				}
				for (int idx : perturbed) {
					int i = group[idx];
					auto& b = w.bodies[i];
					{
						double r = 0.2;
						b.tf.pos += vec2{rng.next_float(-r, r), rng.next_float(-r, r)};
						b.tf.update();
					}
					{
						double r = 0.5;
						b.tf.ang += rng.next_float(-r, r);
						if (rng.next_prob(0.5)) {
							b.tf.ang += TWO_PI / rng.next_int(2, 4);
						}
						b.tf.update();
					}
				}
				rep0(iter, 3) {
					w.step(rng);
				}
				w.step(rng, true);
				if (w.error < oldError + 1.0)
					break;
				w.restore(before);
			}
		}

		if (rng.next_prob(0.2)) {
			w.unfreezeAll();
		}
		rep0(iter, 30) {
			w.step(rng);
		}
		w.step(rng, true);
		if (w.error < oldError + tol * 2) {
			// try harder
			rep0(iter, 30) {
				w.step(rng);
			}
			w.step(rng, true);
		}

		const double maxError = 1.0;

		if (w.error > oldError + tol || w.error > maxError) {
			w.restore(before);
			// w.validateErrors();
			return false;
		}

		if (rng.next_prob(0.1)) {
			diffuseAll(w, rng);
		}

		w.unfreezeAll();

		// w.validateErrors();
		return true;
	}

	vector<vec2> pickCenters(int numCenters, rngen& rng) {
		constexpr double SEARCH_RADIUS = 1;

		double extent = w.size * 0.5;

		vector<vec2> emptyPoints;
		populateEmptyPoints(w, emptyPoints);

		static vector<pair<int, vec2>> candidates;
		candidates.clear();

		int numCandidates = numCenters * 4;

		rep0(c, numCandidates) {
			vec2 candidate = {rng.next_float(-extent, extent), rng.next_float(-extent, extent)};

			int emptyCount = 0;
			constexpr double R2 = SEARCH_RADIUS * SEARCH_RADIUS;
			for (auto& ep : emptyPoints) {
				if ((ep - candidate).len2() < R2) {
					emptyCount++;
				}
			}
			candidates.emplace_back(emptyCount, candidate);
		}
		ranges::sort(candidates, greater{});
		vector<vec2> centers;
		rep0(i, numCenters) {
			centers.push_back(candidates[i].second);
		}
		return centers;
	}
};

class MultiTempSolver {
public:
	rngen rng;
	vector<Annealer> annealers;
	vector<int> swapCounts;
	vector<int> swapTotals;
	int n = -1;
	int mode = -1;

	void solve(int n, int mode) {
		assert_in(n, 1, 200);
		this->n = n;
		this->mode = mode;
		string prefix = "n=" + tos(n) + ":" + tos(mode) + " ";

		double prevSize = INF;

		if (mode == 2 || mode == 3) {
			Snapshot best;
			best.read(bestSnapshotName(n));
			trace(prefix, "enhancing best solution of size ", best.size);
			best.saTries = 0;
			best.saTriesBest = 0;
			best.write(snapshotName(n, mode));
		} else {
			fix(n, mode, rng, rng.next_int(-2, 2) / 2);
		}
		annealers.clear();

		Snapshot initial;
		initial.read(snapshotName(n, mode));

		static World w;
		w.init(n, rng);
		w.restore(initial);
		w.unfreezeAll();
		w.step(rng, true);
		if (mode == 4 || mode == 5) {
			assert_eq(n % 2, 0);
			w.forceSymmetry();
			diffuse(w, rng);
			assert_lt(w.error, 1e-6);
			if (w.error > 0) {
				expand(w, rng, mode, 1 + 1e-8, INF);
			}
		}
		if (mode == 2) {
			if (w.error > 0) {
				expand(w, rng, mode, 1 + 1e-8, INF);
			}
		}

		// check oob
		bool ng = false;
		rep0(i, n) {
			auto& b = w.bodies[i + 1];
			if (b.tf.pos.x < -w.size * 0.5 || b.tf.pos.x > w.size * 0.5 || b.tf.pos.y < -w.size * 0.5 ||
				b.tf.pos.y > w.size * 0.5) {
				trace(prefix, "body ", i + 1, " out of bounds: ", b.tf.pos);
				ng = true;
			}
		}
		if (ng) {
			// delete snapshot and exit
			trace(prefix, "deleting snapshot due to out of bounds");
			int ret = remove(snapshotName(n, mode).c_str());
			assert_eq(ret, 0);
			return;
		}

		w.save(initial);

		w.saTriesBest = 0;

		while (true) {
			const int numTemps = mode >= 1 && mode <= 4 ? 10 : ilinearmap(8, 12, 20, 200, n);
			const int maxIters = mode >= 1 ? (int) INF : 3000;
			auto [best, bestError] = runSa(initial, numTemps, maxIters);
			w.restore(best);
			diffuseAll(w, rng);
			double currentBest = readCurrentBestSize(n);
			double currentSymmetricBest = readCurrentSymmetricBestSize(n);

			bool ng = false;
			// check oob
			rep0(i, n) {
				auto& b = w.bodies[i + 1];
				if (b.tf.pos.x < -w.size * 0.5 || b.tf.pos.x > w.size * 0.5 || b.tf.pos.y < -w.size * 0.5 ||
					b.tf.pos.y > w.size * 0.5) {
					trace(prefix, "body ", i + 1, " out of bounds: ", b.tf.pos);
					ng = true;
				}
			}
			if ((mode == 2 || mode == 3) && w.size > currentBest + 1e-5) {
				trace(prefix, "best updated outside this solver: ", currentBest, ", restarting...");
				return;
			}
			if (mode == 4 && w.size > currentSymmetricBest + 1e-5) {
				trace(prefix, "symmetric best updated outside this solver: ", currentSymmetricBest,
					", restarting...");
				return;
			}
			if (ng) {
				// delete snapshot and exit
				trace(prefix, "deleting snapshot...");
				int ret = remove(snapshotName(n, mode).c_str());
				assert_eq(ret, 0);
				return;
			}

			if (bestError == 0 && w.error > 0) {
				trace(prefix, "warning: best error is 0 but current error is ", w.error);
			}

			if (bestError == 0 && w.error == 0) {
				assert_eq(w.error, 0);
				while (w.error == 0) {
					bool fine = mode == 2 || w.size < currentBest;
					compress(w, rng, mode, fine ? 0.999999 : 0.99999);
					if (w.size < currentBest) {
						fine = true;
					}
					assert_eq(w.error, 0);
					w.saTries = 0;
					trace("n=", n, " !!! solution found !!! size=", w.size, " (diff: ", currentBest - w.size,
						")");
					if (w.size < currentBest) {
						currentBest = w.size;
						w.saTriesBest = 0;
						writeSolution(w, mode);
					}
					if (w.symmetric && w.size < currentSymmetricBest) {
						Snapshot symSnap;
						w.save(symSnap);
						symSnap.write(snapshotName(n, 4));
						trace("n=", n, " !!!!!! symmetric solution updated !!!!!! size=", w.size,
							" (diff: ", currentSymmetricBest - w.size, ")");
					}
					prevSize = w.size;
					w.size *= fine ? 0.99999 : 0.9999;
					diffuse(w, rng, INF);
					w.save(initial);
					if (mode != 1 && mode != 4) {
						initial.write(snapshotName(n, mode));
					}
				}
			} else {
				double effectiveSize = prevSize == INF ? w.size : prevSize;
				double effectiveBest = mode == 5 ? currentSymmetricBest : currentBest;
				if ((w.saTriesBest >= maxIters * 10 ||
						w.saTriesBest >= maxIters * 8 && effectiveSize - effectiveBest > 0.001 ||
						w.saTriesBest >= maxIters * 7 && effectiveSize - effectiveBest > 0.002 ||
						w.saTriesBest >= maxIters * 6 && effectiveSize - effectiveBest > 0.003 ||
						w.saTriesBest >= maxIters * 5 && effectiveSize - effectiveBest > 0.004 ||
						w.saTriesBest >= maxIters * 4 && effectiveSize - effectiveBest > 0.005 ||
						w.saTriesBest >= maxIters * 3 && effectiveSize - effectiveBest > 0.006 ||
						w.saTriesBest >= maxIters * 2 && effectiveSize - effectiveBest > 0.007 ||
						w.saTriesBest >= maxIters && effectiveSize - effectiveBest > 0.008) &&
					mode == 0) {
					// remove ss file
					trace("deleting snapshot for n=", n, " due to no improvement");
					int ret = remove(snapshotName(n, mode).c_str());
					assert_eq(ret, 0);
					return;
				}
				const bool allowExpand = false;
				if (allowExpand) {
					double targetSize = w.size * 0.25 + currentBest * 0.75;
					if (w.size > currentBest) {
						targetSize = w.size * 1.00005;
					}
					constexpr double MIN_SCORE_DECREASE = 0.00001;
					double minSize = sqrt(prevSize * prevSize - MIN_SCORE_DECREASE * n);
					mineq(targetSize, minSize);
					if (w.size < targetSize) {
						w.size = targetSize;
						trace("n=", n, " giving up on current size, expanding to ", w.size);
					}
				}
				w.step(rng, true);
				w.save(initial);
			}
		}
	}

private:
	pair<Snapshot, double> runSa(const Snapshot& initial, int numTemps, int maxIters) {
		string prefix = "n=" + tos(n) + ":" + tos(mode) + " ";
		double currentBest = readCurrentBestSize(n);
		double currentSymmetricBest = readCurrentSymmetricBestSize(n);
		double currentEffectiveBest = mode == 4 ? currentSymmetricBest : currentBest;

		trace(prefix, show(initial.size, currentBest), " diff: ", currentBest - initial.size);

		auto best = initial;
		double bestScore = INF;

		const double T_FROM = 0.1;
		const double T_TO = 0.02;
		int noHit = 0;
		annealers.clear();
		rep0(i, numTemps) {
			double t = (double) i / (numTemps - 1);
			// double temp = exp_interp(T_FROM, T_TO, t);
			double temp = exp_interp(T_FROM, T_TO, pow(t, 1.3));
			auto& ann = annealers.emplace_back(i);
			ann.initialize(initial, rng);
			if (mode == 4 || mode == 5) {
				ann.w.forceSymmetry();
				ann.w.step(rng);
				ann.w.step(rng, true);
			}
			ann.temp = temp;
			if (i == numTemps - 1) {
				ann.temp *= 0.5;
			}
			trace(prefix, "initialized annealer ", i, " with temp=", ann.temp);
		}
		bestScore = annealers[0].w.error;
		if (bestScore == 0) {
			return {best, bestScore};
		}

		swapCounts.resize(numTemps - 1, 0);
		swapTotals.resize(numTemps - 1, 0);

		int injectInterval = 500;
		switch (mode) {
		case 1:
		case 2:
		case 4:
			injectInterval = ilinearmap(20000, 5000, 30, 200, n);
			break;
		case 3:
			injectInterval = 100000;
			break;
		}
		trace(prefix, "inject interval: ", injectInterval);

		rep0(iter, maxIters) {
			if (iter % 100 == 0) {
				double newCurrentBest = readCurrentBestSize(n);
				double newSymmetricBest = readCurrentSymmetricBestSize(n);
				double newEffectiveBest = mode == 4 ? newSymmetricBest : newCurrentBest;

				if (currentEffectiveBest > newEffectiveBest + 1e-5) {
					trace(
						prefix, "best updated outside this solver: ", newEffectiveBest, ", exiting runSa...");
					trace(prefix, show(currentEffectiveBest, newEffectiveBest));
					return {best, bestScore};
				}
			}

			noHit++;
			for (auto& ann : annealers) {
				ann.stepSa(mode, rng);
				if (mineq(bestScore, ann.w.error)) {
					ann.w.save(best);

					trace(prefix, "error=", bestScore, " id=", ann.id, " iter=", iter, " sa=", ann.w.saTries,
						" saB=", ann.w.saTriesBest, " (diff: ", currentBest - ann.w.size, ")");

					diffuse(ann.w, rng);
					if (mineq(bestScore, ann.w.error)) {
						ann.w.save(best);
						trace(prefix, "  -> ", ann.w.error);
					}
					noHit = 0;
					if (mode != 1 && mode != 4) {
						best.write(snapshotName(n, mode));
					}
					if (bestScore == 0) {
						return {best, bestScore};
					}
				}
			}
			if (iter % injectInterval == 0) {
				// injecting best state into the hottest annealer
				int saTries = annealers[0].w.saTries;
				int saTriesBest = annealers[0].w.saTriesBest;
				trace(prefix, "injecting best... error=", bestScore, " iter=", iter, " sa=", saTries,
					" saB=", saTriesBest, " (diff: ", currentBest - best.size, ")");
				annealers[0].initialize(best, rng);
				annealers[0].w.saTries = saTries;
				annealers[0].w.saTriesBest = saTriesBest;
				noHit = 0;
			}
			if (iter % 10 == 0) {
				for (int i = 0; i < numTemps - 1; i += 2) {
					swapStates(i, i + 1, rng);
				}
				for (int i = 1; i < numTemps - 1; i += 2) {
					swapStates(i, i + 1, rng);
				}
			}
			if ((iter + 1) % 5000 == 0) {
				// print swap stats
				rep0(i, numTemps - 1) {
					double ratio = (double) swapCounts[i] / max(1, swapTotals[i]);
					trace(prefix, i, "-", i + 1, ": ", swapCounts[i], "/", swapTotals[i], " (",
						round(ratio * 10000) / 100, " %)");
				}
				// clear stats
				rep0(i, numTemps - 1) {
					swapCounts[i] = 0;
					swapTotals[i] = 0;
				}
			}
		}
		best.saTries = annealers[0].w.saTries;
		best.saTriesBest = annealers[0].w.saTriesBest;
		if (mode != 1 && mode != 4) {
			best.write(snapshotName(n, mode));
		}
		return {best, bestScore};
	}

	void swapStates(int i, int j, rngen& rng) {
		auto& annA = annealers[i];
		auto& annB = annealers[j];

		double prob = min(1.0, exp((1 / annA.temp - 1 / annB.temp) * (annA.w.error - annB.w.error)));
		swapTotals[i]++;
		if (rng.next_prob(prob)) {
			swapCounts[i]++;
			// trace(i, " <-> ", j, " (p=", prob, ", ",
			// 	round((double) swapCounts[i] / swapTotals[i] * 10000) / 100, " %)");
			swap(annA, annB);
			swap(annA.id, annB.id);
			swap(annA.temp, annB.temp);
		}
	}
};

int main(int argc, char* argv[]) {

#define MAKE_INITIAL_SOLUTION 0

#if MAKE_INITIAL_SOLUTION
	InitialSolver sol;
	int n;
	int forceSign = 0;
	if (argc >= 2) {
		n = atoi(argv[1]);
		if (argc >= 3) {
			forceSign = atoi(argv[2]);
		}
	} else {
		cin >> n;
		string rest;
		getline(cin, rest);
		if (!rest.empty()) {
			stringstream ss(rest);
			int i;
			if (ss >> i) {
				forceSign = i;
			}
		}
	}
	sol.symmetric = false;
	sol.solve(n, 1, forceSign);

	return 0;
#else
	if (true) {
		int n;
		int mode = 0;
		if (argc >= 2) {
			n = atoi(argv[1]);
			if (argc >= 3) {
				mode = atoi(argv[2]);
			}
		} else {
			cin >> n;
			string rest;
			getline(cin, rest);
			if (!rest.empty()) {
				stringstream ss(rest);
				int i;
				if (ss >> i) {
					mode = i;
				}
			}
		}
		assert_in(n, 1, 200);
		MultiTempSolver s;
		while (true) {
			s.solve(n, mode);
		}
	}

	return 0;
#endif
}
