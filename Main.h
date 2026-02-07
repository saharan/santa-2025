#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <chrono>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <ostream>
#include <queue>
#include <ranges>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// note: a huge library begins, the main part starts around line 3150

namespace shr {
	namespace basic {
		using namespace std;
		using uchar = unsigned char;
		using uint = unsigned int;
		using ushort = unsigned short;
		using ull = unsigned long long;
		using ll = long long;
		using pii = pair<int, int>;
		using pdi = pair<double, int>;
		function<void()> on_abort = nullptr;

// to overload macros define foo_N for each N and then use SHR_OVERLOAD(foo, __VA_ARGS__)
#define SHR_VA_COUNT_IMPL(_1, _2, _3, _4, _5, _6, _7, _8, _9, count, ...) count
#define SHR_VA_COUNT(...) SHR_VA_COUNT_IMPL(__VA_ARGS__, 9, 8, 7, 6, 5, 4, 3, 2, 1)
#define SHR_CAT(macro, count) macro##count
#define SHR_OVERLOAD_IMPL(macro, ...) SHR_CAT(macro##_, __VA_ARGS__)
#define SHR_OVERLOAD(macro, ...) SHR_OVERLOAD_IMPL(macro, SHR_VA_COUNT(__VA_ARGS__))(__VA_ARGS__)

		template <class Abort>
		struct bombstream {
			string cond;
			string note;
			const char* file;
			int line;
			ostringstream os;
			Abort abort;

			bombstream(const string& cond, const string& note, const char* file, int line, Abort abort)
				: cond(cond), note(note), file(file), line(line), abort(abort) {
			}

			~bombstream() {
				cerr << "FAIL: " << cond << " is false" << endl;
				if (!note.empty())
					cerr << "    " << note << endl;
				if (string msg = os.str(); !msg.empty())
					cerr << "    " << msg << endl;
				cerr << "    at " << file << ":" << line << endl;
				if (on_abort) {
					on_abort();
				}
				abort();
			}

			template <class T>
			bombstream& operator<<(T a) {
				os << a;
				return *this;
			}
		};

		int len(const string& a) {
			return (int) a.length();
		}

		template <class T>
		int len(const vector<T>& a) {
			return (int) a.size();
		}

		template <class T>
		int len(const set<T>& a) {
			return (int) a.size();
		}

		template <class T>
		int len(const unordered_set<T>& a) {
			return (int) a.size();
		}

		template <class T>
		int len(const deque<T>& a) {
			return (int) a.size();
		}

		template <class T>
		int len(const queue<T>& a) {
			return (int) a.size();
		}

		template <class T>
		int len(const priority_queue<T>& a) {
			return (int) a.size();
		}

		template <class T, size_t N>
		int len(const array<T, N>& a) {
			return (int) a.size();
		}

		template <class T, int N>
		int len(const T (&a)[N]) {
			return N;
		}

		template <class T, int N>
		void clear_with(T (&a)[N], int val) {
			memset(a, val, sizeof(a));
		}

		template <totally_ordered T>
		bool mineq(T& current_min, T candidate) {
			if (candidate < current_min) {
				current_min = candidate;
				return true;
			}
			return false;
		}

		template <totally_ordered T>
		bool maxeq(T& current_max, T candidate) {
			if (candidate > current_max) {
				current_max = candidate;
				return true;
			}
			return false;
		}

		constexpr int signum(int a) {
			return (a > 0) - (a < 0);
		}

		constexpr int signum(ll a) {
			return (a > 0) - (a < 0);
		}

		constexpr int signum(double a) {
			return (a > 0) - (a < 0);
		}

		constexpr double linearstep(double edge0, double edge1, double t) {
			return clamp((t - edge0) / (edge1 - edge0), 0.0, 1.0);
		}

		constexpr double linearmap(double value0, double value1, double edge0, double edge1, double t) {
			return value0 + (value1 - value0) * linearstep(edge0, edge1, t);
		}

		constexpr int ilinearmap(int value0, int value1, double edge0, double edge1, double t) {
			int sign = signum(value1 - value0);
			return clamp((int) round(linearmap(value0 - sign * 0.5, value1 + sign * 0.5, edge0, edge1, t)),
				min(value0, value1), max(value0, value1));
		}

		constexpr double smoothstep(double edge0, double edge1, double t) {
			t = linearstep(edge0, edge1, t);
			return t * t * (3 - 2 * t);
		}

		double exp_interp(double from, double to, double t) {
			return pow(from, 1 - t) * pow(to, t);
		}
	} // namespace basic
	using namespace basic;

	namespace tos_internal {
		struct tos_option {
			optional<string> separator = nullopt;
			optional<int> break_every = nullopt;
			optional<bool> asint = nullopt;

			template <class T>
			static optional<T> merge(optional<T> a, optional<T> b) {
				assert(!a.has_value() || !b.has_value());
				return a.has_value() ? a : b;
			}

			tos_option operator|(const tos_option& o) const {
				tos_option res;
				res.separator = merge(separator, o.separator);
				res.break_every = merge(break_every, o.break_every);
				res.asint = merge(asint, o.asint);
				return res;
			}
		};

		template <class T>
		struct tos_value {
			using value_type = T;
			const T& value;
			tos_option option;
		};

		struct tos_modifier {
			tos_option option;

			template <class T>
			friend tos_value<T> operator|(const T& v, const tos_modifier& o) {
				return {v, o.option};
			}

			template <class T, int N>
			friend tos_value<T[N]> operator|(const T (&v)[N], const tos_modifier& o) {
				return {v, o.option};
			}

			template <class T>
			friend tos_value<T> operator|(const tos_value<T>& v, const tos_modifier& o) {
				return {v.value, v.option | o.option};
			}
		};

		template <class T>
		concept printable = requires(T t, ostream& out) { out << t; };

		template <class T>
		concept has_str = requires(T t) {
			{ t.str() } -> convertible_to<string>;
		};

		template <class T>
		concept is_tos_value = is_same_v<T, tos_value<class T::value_type>>;

		struct printer {
			static string tos(const char* s) {
				return string(s);
			}

			template <class T>
			static string tos(const tos_value<T>& t) {
				auto& v = t.value;
				auto& o = t.option;
				return to_string(v);
			}

			template <printable T>
			static string tos(const tos_value<T>& t) {
				auto& v = t.value;
				auto& o = t.option;
				bool asint = o.asint.value_or(false);
				ostringstream os;
				if constexpr (is_same_v<decay_t<T>, char>) {
					if (asint) {
						os << (int) v;
					} else {
						os << v;
					}
				} else {
					os << v;
				}
				return os.str();
			}

			template <class T>
			requires(has_str<T> && !printable<T>)
			static string tos(const tos_value<T>& t) {
				auto& v = t.value;
				auto& o = t.option;
				return v.str();
			}

			template <class T, class U>
			static string tos(const tos_value<pair<T, U>>& t) {
				auto& v = t.value;
				auto& o = t.option;
				return "(" + tos(v.first) + ", " + tos(v.second) + ")";
			}

			template <class... Ts>
			static string tos(const tos_value<tuple<Ts...>>& t) {
				auto& v = t.value;
				auto& o = t.option;
				vector<string> strs;
				apply(
					[&strs](const auto&... args) {
						((strs.push_back(tos(args)), ...));
					},
					v);
				return "(" + join(strs, o) + ")";
			}

			template <class T>
			requires(!printable<T>)
			static string tos(const tos_value<T>& t) {
				auto& v = t.value;
				auto& o = t.option;
				bool asint = o.asint.value_or(false);
				auto from = v.begin();
				auto until = v.end();
				vector<string> strs;
				while (from != until) {
					if constexpr (is_same_v<decay_t<decltype(*from)>, char>) {
						strs.push_back(asint ? tos((int) *from) : tos(*from));
					} else {
						strs.push_back(tos(*from));
					}
					from++;
				}
				return "{" + join(strs, o) + "}";
			}

			template <class T, int N>
			static string tos(const tos_value<T[N]>& t) {
				auto& v = t.value;
				auto& o = t.option;
				bool asint = o.asint.value_or(false);
				vector<string> strs;
				for (int i = 0; i < N; i++) {
					if constexpr (is_same_v<decay_t<T>, char>) {
						strs.push_back(asint ? tos((int) v[i]) : tos(v[i]));
					} else {
						strs.push_back(tos(v[i]));
					}
				}
				return "{" + join(strs, o) + "}";
			}

			template <class T>
			requires(!is_tos_value<T>)
			static string tos(const T& t) {
				return tos(t | tos_modifier{});
			}

		private:
			static string join(vector<string>& strs, tos_option o) {
				ostringstream os;
				string sep = o.separator.value_or(", ");
				bool do_break = o.break_every.has_value() && len(strs) > o.break_every.value();
				if (do_break) {
					int rows = o.break_every.value();
					// pad with spaces
					if (rows > 1) {
						for (int i = 0; i < rows; i++) {
							int max_len = 0;
							for (int j = i; j < len(strs); j += rows) {
								max_len = max(max_len, len(strs[j]));
							}
							for (int j = i; j < len(strs); j += rows) {
								strs[j] = string(max_len - len(strs[j]), ' ') + strs[j];
							}
						}
					}
					os << endl;
					for (int i = 0; i < len(strs); i++) {
						if (i % rows == 0)
							os << "  ";
						os << strs[i];
						os << sep;
						if (i % rows == rows - 1 || i == len(strs) - 1)
							os << endl;
					}
				} else {
					for (int i = 0; i < len(strs); i++) {
						if (i > 0) {
							os << sep;
						}
						os << strs[i];
					}
				}
				return os.str();
			}
		};

	} // namespace tos_internal
	using namespace tos_internal;

	namespace tos_impl {
		namespace mods {
			tos_modifier sep(const string& s) {
				tos_option o;
				o.separator = s;
				return {o};
			}

			tos_modifier br(int n = 1) {
				tos_option o;
				o.break_every = n;
				return {o};
			}

			tos_modifier asint() {
				tos_option o;
				o.asint = true;
				return {o};
			}
		} // namespace mods

		template <class T>
		string tos(const T& t) {
			return printer::tos(t);
		}

		namespace lambda {
			template <ranges::range Range, class F>
			auto map(Range& as, F f) {
				using T = decltype(f(*as.begin()));
				vector<T> res;
				for (auto& a : as) {
					res.push_back(f(a));
				}
				return res;
			}

			template <ranges::range Range, class F>
			auto map(const Range& as, F f) {
				using T = decltype(f(*as.begin()));
				vector<T> res;
				for (auto& a : as) {
					res.push_back(f(a));
				}
				return res;
			}

			template <ranges::range Range>
			string join(const Range& as, string sep) {
				ostringstream os;
				bool first = true;
				for (const auto& a : as) {
					if (first)
						first = false;
					else
						os << sep;
					os << tos(a);
				}
				return os.str();
			}

			template <ranges::range Range>
			auto zip(const Range& as, const Range& bs) {
				using A = ranges::range_value_t<Range>;
				using B = ranges::range_value_t<Range>;
				vector<pair<A, B>> res;
				auto a = as.begin();
				auto b = bs.begin();
				while (a != as.end() && b != bs.end()) {
					res.emplace_back(*a++, *b++);
				}
				return res;
			}

			template <ranges::range RangeA, ranges::range RangeB, class F>
			auto zip_with(const RangeA& as, const RangeB& bs, F f) {
				using T = decltype(f(*as.begin(), *bs.begin()));
				vector<T> res;
				auto a = as.begin();
				auto b = bs.begin();
				while (a != as.end() && b != bs.end()) {
					res.push_back(f(*a++, *b++));
				}
				return res;
			}

			template <ranges::range RangeA, ranges::range RangeB, class F>
			auto zip_with(RangeA& as, RangeB& bs, F f) {
				using T = decltype(f(*as.begin(), *bs.begin()));
				vector<T> res;
				auto a = as.begin();
				auto b = bs.begin();
				while (a != as.end() && b != bs.end()) {
					res.push_back(f(*a++, *b++));
				}
				return res;
			}
		} // namespace lambda

// handy debug macros
#define SHR_SHOW_BASE(...)                                        \
	([](const vector<string>& keys, const vector<string>& vals) { \
		return lambda::join(lambda::zip_with(keys, vals,          \
								[](auto& a, auto& b) {            \
									return a + " = " + b;         \
								}),                               \
			", ");                                                \
	})(__VA_ARGS__)
#define SHR_SHOW_1(a) SHR_SHOW_BASE({#a}, {tos(a)})
#define SHR_SHOW_2(a, b) SHR_SHOW_BASE({#a, #b}, {tos(a), tos(b)})
#define SHR_SHOW_3(a, b, c) SHR_SHOW_BASE({#a, #b, #c}, {tos(a), tos(b), tos(c)})
#define SHR_SHOW_4(a, b, c, d) SHR_SHOW_BASE({#a, #b, #c, #d}, {tos(a), tos(b), tos(c), tos(d)})
#define SHR_SHOW_5(a, b, c, d, e) \
	SHR_SHOW_BASE({#a, #b, #c, #d, #e}, {tos(a), tos(b), tos(c), tos(d), tos(e)})
#define SHR_SHOW_6(a, b, c, d, e, f) \
	SHR_SHOW_BASE({#a, #b, #c, #d, #e, #f}, {tos(a), tos(b), tos(c), tos(d), tos(e), tos(f)})
#define SHR_SHOW_7(a, b, c, d, e, f, g) \
	SHR_SHOW_BASE({#a, #b, #c, #d, #e, #f, #g}, {tos(a), tos(b), tos(c), tos(d), tos(e), tos(f), tos(g)})
#define SHR_SHOW_8(a, b, c, d, e, f, g, h) \
	SHR_SHOW_BASE(                         \
		{#a, #b, #c, #d, #e, #f, #g, #h}, {tos(a), tos(b), tos(c), tos(d), tos(e), tos(f), tos(g), tos(h)})
#define SHR_SHOW_9(a, b, c, d, e, f, g, h, i)           \
	SHR_SHOW_BASE({#a, #b, #c, #d, #e, #f, #g, #h, #i}, \
		{tos(a), tos(b), tos(c), tos(d), tos(e), tos(f), tos(g), tos(h), tos(i)})
#define show(...) SHR_OVERLOAD(SHR_SHOW, __VA_ARGS__)

// fancy assert macros
#ifdef NDEBUG
#undef assert
#define assert(...) \
	if (false)      \
	cerr
#define assert_op(a, b) assert()
#define assert_eq(a, b) assert()
#define assert_ne(a, b) assert()
#define assert_lt(a, b) assert()
#define assert_le(a, b) assert()
#define assert_gt(a, b) assert()
#define assert_ge(a, b) assert()
#define assert_in(a, lo, hi) assert()
#define assert_size(a, n) assert()
#define fail(...) assert()
#else
#undef assert
#define SHR_ABORT \
	[]() {        \
		abort();  \
	}
#define assert(cond, ...) \
	if (!(cond))          \
	bombstream(#cond, "" __VA_OPT__(+show(__VA_ARGS__)), __FILE__, __LINE__, SHR_ABORT)
#define assert_op(a, op, b)                              \
	if (!((a) op(b)))                                    \
	bombstream("("s + #a + ") " + #op + " (" + #b + ")", \
		"i.e. " + tos(a) + " " + #op + " " + tos(b) + " doesn't hold", __FILE__, __LINE__, SHR_ABORT)
#define assert_in(a, lo, hi)                                                                          \
	if (!((a) >= (lo) && (a) <= (hi)))                                                                \
	bombstream("("s + #lo + ") <= (" + #a + ") <= (" + #hi + ")",                                     \
		"i.e. " + tos(lo) + " <= " + tos(a) + " <= " + tos(hi) + " doesn't hold", __FILE__, __LINE__, \
		SHR_ABORT)
#define assert_size(a, n)                           \
	if (!((a) >= 0 && (a) < (n)))                   \
	bombstream("0 <= ("s + #a + ") < (" + #n + ")", \
		"i.e. 0 <= " + tos(a) + " < " + tos(n) + " doesn't hold", __FILE__, __LINE__, SHR_ABORT)
#define assert_eq(a, b) assert_op(a, ==, b)
#define assert_ne(a, b) assert_op(a, !=, b)
#define assert_lt(a, b) assert_op(a, <, b)
#define assert_le(a, b) assert_op(a, <=, b)
#define assert_gt(a, b) assert_op(a, >, b)
#define assert_ge(a, b) assert_op(a, >=, b)
#define fail(...) assert(false, __VA_ARGS__)
#endif
	} // namespace tos_impl
	using namespace tos_impl;

	namespace timer {
		double time_scale = 1.0;

		// return in ms
		int timer(bool reset = false) {
			static auto st = chrono::system_clock::now();
			if (reset) {
				st = chrono::system_clock::now();
				return 0;
			} else {
				auto en = chrono::system_clock::now();
				int elapsed = (int) chrono::duration_cast<chrono::milliseconds>(en - st).count();
				return (int) round(elapsed / time_scale);
			}
		}
	} // namespace timer

	namespace tracer {
		bool debug = true;

		template <class... Rest>
		void tracen(const Rest&... rest) {
			if (!debug)
				return;
			((cerr << tos(rest)), ...);
		}

		template <class... Rest>
		void trace(const Rest&... rest) {
			if (!debug)
				return;
			((cerr << tos(rest)), ...);
			cerr << endl;
		}
	} // namespace tracer
	using namespace tracer;

	namespace random {
		class rngen {
		public:
			rngen() {
			}

			// to avoid bugs
			rngen(const rngen&) = delete;

			rngen& operator=(const rngen&&) = delete;

			rngen(int s) {
				seed(s);
			}

			ull get_state() {
				return state;
			}

			void set_state(ull state) {
				this->state = state;
			}

			void seed(int s) {
				state = s + INCR;
				next32();
			}

			int next_int() {
				return next31();
			}

			int next_int(int mod) {
				assert_gt(mod, 0);
				return (int) ((ull) next31() * mod >> 31);
			}

			int next_int(int min, int max) {
				return min + next_int(max - min + 1);
			}

			uint next_uint() {
				return next32();
			}

			ull next_ull() {
				return (ull) next32() << 32 | next32();
			}

			double next_float() {
				return (double) next32() / (double) 0x100000000;
			}

			double next_float(double min, double max) {
				return min + next_float() * (max - min);
			}

			double next_normal() {
				return sqrt(-2 * log(next_float())) * cos(6.283185307179586 * next_float());
			}

			double next_normal(double mean, double sigma) {
				return mean + next_normal() * sigma;
			}

			bool next_prob(double p) {
				return next_float() < p;
			}

		private:
			static constexpr ull MULT = 0x8b46ad15ae59daadull;
			static constexpr ull INCR = 0xf51827be20401689ull;
			ull state = (ull) chrono::duration_cast<chrono::nanoseconds>(
				chrono::system_clock::now().time_since_epoch())
							.count();

			uint next32() {
				uint r = (uint) (state >> 59);
				state = state * MULT + INCR;
				state ^= state >> 18;
				uint t = (uint) (state >> 27);
				return t >> r | t << (-r & 31);
			}

			int next31() {
				return (int) (next32() & 0x7fffffff);
			}
		};

		void random_permutation(int* a, int n, rngen& rng) {
			assert_ge(n, 0);
			if (n == 0)
				return;
			a[0] = 0;
			for (int i = 1; i < n; i++) {
				a[i] = i;
				swap(a[i], a[rng.next_int(i + 1)]);
			}
		}

		template <class RandomAccessContainer>
		void shuffle(RandomAccessContainer& c, rngen& rng) {
			int n = len(c);
			for (int i = 1; i < n; i++) {
				swap(c[i], c[rng.next_int(i + 1)]);
			}
		}

		template <class RandomAccessContainer>
		auto& random_pick(RandomAccessContainer& c, rngen& rng) {
			return c[rng.next_int(len(c))];
		}

		template <class RandomAccessContainer>
		const auto& random_pick(const RandomAccessContainer& c, rngen& rng) {
			return c[rng.next_int(len(c))];
		}

		template <class T, int N>
		T& random_pick(T (&c)[N], rngen& rng) {
			return c[rng.next_int(N)];
		}

		template <class T, int N>
		const T& random_pick(const T (&c)[N], rngen& rng) {
			return c[rng.next_int(N)];
		}
	} // namespace random
	using namespace random;

	namespace ds {
		// - random access: O(1)
		// - push: O(1)
		// - insert: n/a
		// - erase by position: O(1), unstable
		// - erase by element: n/a
		// - max size: fixed
		template <class T, int N>
		class fast_vector {
		private:
			T raw_data[N];
			int num = 0;

		public:
			using iterator = T*;
			using const_iterator = const T*;

			constexpr fast_vector() {
			}

			// initializer list constructor
			constexpr fast_vector(initializer_list<T> init) : num((int) init.size()) {
				assert_le(num, N);
				int i = 0;
				for (const auto& x : init) {
					raw_data[i++] = x;
				}
			}

			T* data() {
				return raw_data;
			}

			const T* data() const {
				return raw_data;
			}

			iterator begin() {
				return raw_data;
			}

			iterator end() {
				return raw_data + num;
			}

			const_iterator begin() const {
				return raw_data;
			}

			const_iterator end() const {
				return raw_data + num;
			}

			void push_back(T a) {
				assert_lt(num, N);
				raw_data[num++] = a;
			}

			template <class... Args>
			T& emplace_back(Args&&... args) {
				push_back(T(std::forward<Args>(args)...));
				return raw_data[num - 1];
			}

			void erase(iterator where) {
				assert_in(where, begin(), end());
				*where = raw_data[--num];
			}

			void pop_back() {
				assert_gt(num, 0);
				num--;
			}

			void clear() {
				num = 0;
			}

			T& operator[](int i) {
				assert_size(i, num);
				return raw_data[i];
			}

			const T& operator[](int i) const {
				assert_size(i, num);
				return raw_data[i];
			}

			T& back() {
				assert_gt(num, 0);
				return raw_data[num - 1];
			}

			const T& back() const {
				assert_gt(num, 0);
				return raw_data[num - 1];
			}

			int size() const {
				return num;
			}

			bool empty() const {
				return num == 0;
			}
		};

		// fast-clearing array
		template <class T, int N, T DefaultValue = (T) 0>
		class fast_array {
		private:
			struct iterator {
				using difference_type = ptrdiff_t;
				using value_type = T;
				using pointer = T*;
				using reference = T&;
				using iterator_category = forward_iterator_tag;
				fast_array& self;
				int index;

				iterator& operator++() {
					index++;
					return *this;
				}

				iterator operator++(int) {
					iterator tmp = *this;
					index++;
					return tmp;
				}

				T& operator*() {
					return self[index];
				}

				bool operator==(const iterator& other) const {
					return index == other.index;
				}
			};

			struct const_iterator {
				using difference_type = ptrdiff_t;
				using value_type = T;
				using pointer = const T*;
				using reference = const T&;
				using iterator_category = forward_iterator_tag;
				const fast_array& self;
				int index;

				const_iterator& operator++() {
					index++;
					return *this;
				}

				const_iterator operator++(int) {
					const_iterator tmp = *this;
					index++;
					return tmp;
				}

				const T& operator*() const {
					return self[index];
				}

				bool operator==(const const_iterator& other) const {
					return index == other.index;
				}
			};

			mutable T data[N];

			mutable ushort times[N] = {};
			ushort time = 1;

			T& get(int i) const {
				if (times[i] != time) {
					times[i] = time;
					data[i] = DefaultValue;
				}
				return data[i];
			}

		public:
			fast_array() {
			}

			iterator begin() {
				return {*this, 0};
			}

			iterator end() {
				return {*this, N};
			}

			const_iterator begin() const {
				return {*this, 0};
			}

			const_iterator end() const {
				return {*this, N};
			}

			void clear() {
				if (++time == 0) { // in case of overflow
					memset(times, 0, sizeof(times));
					time = 1;
				}
			}

			T& operator[](int i) {
				assert_size(i, N);
				return get(i);
			}

			const T& operator[](int i) const {
				assert_size(i, N);
				return get(i);
			}

			int size() const {
				return N;
			}
		};

		// - random access: O(1), unordered
		// - insert: O(1)
		// - erase: O(1)
		// - contains: O(1)
		// - clear: O(1)
		// - max value: fixed
		template <int N>
		class fast_iset {
		private:
			int data[N];
			mutable int indices[N];
			int num = 0;

			mutable ushort times[N] = {};
			ushort time = 1;

			int get_index(int a) const {
				indices[a] |= -(times[a] != time);
				times[a] = time;
				return indices[a];
			}

		public:
			struct iterator {
				using difference_type = ptrdiff_t;
				using value_type = int;
				using pointer = int*;
				using reference = int&;
				using iterator_category = forward_iterator_tag;
				fast_iset& self;
				int index;

				iterator& operator++() {
					index++;
					return *this;
				}

				iterator operator++(int) {
					iterator tmp = *this;
					index++;
					return tmp;
				}

				int& operator*() {
					return self.data[index];
				}

				strong_ordering operator<=>(const iterator& other) const {
					return index <=> other.index;
				}

				bool operator==(const iterator& other) const {
					return index == other.index;
				}
			};

			struct const_iterator {
				using difference_type = ptrdiff_t;
				using value_type = int;
				using pointer = const int*;
				using reference = const int&;
				using iterator_category = forward_iterator_tag;
				const fast_iset& self;
				int index;

				const_iterator& operator++() {
					index++;
					return *this;
				}

				const_iterator operator++(int) {
					const_iterator tmp = *this;
					index++;
					return tmp;
				}

				const int& operator*() const {
					return self.data[index];
				}

				strong_ordering operator<=>(const const_iterator& other) const {
					return index <=> other.index;
				}

				bool operator==(const const_iterator& other) const {
					return index == other.index;
				}
			};

			fast_iset() {
				memset(indices, -1, sizeof(indices));
			}

			iterator begin() {
				return {*this, 0};
			}

			iterator end() {
				return {*this, num};
			}

			const_iterator begin() const {
				return {*this, 0};
			}

			const_iterator end() const {
				return {*this, num};
			}

			bool insert(int a) {
				assert_size(a, N);
				if (get_index(a) != -1)
					return false;
				data[num] = a;
				indices[a] = num;
				num++;
				return true;
			}

			bool erase(int a) {
				assert_size(a, N);
				int index = get_index(a);
				if (index == -1)
					return false;
				assert_gt(num, 0);
				indices[data[index] = data[--num]] = index;
				indices[a] = -1;
				return true;
			}

			void clear() {
				if (++time == 0) { // in case of overflow
					memset(times, 0, sizeof(times));
					time = 1;
				}
				num = 0;
			}

			bool contains(int a) const {
				assert_size(a, N);
				return get_index(a) != -1;
			}

			const int operator[](int i) const {
				assert_size(i, num);
				return data[i];
			}

			int size() const {
				return num;
			}

			bool empty() const {
				return num == 0;
			}
		};

		template <int N>
		int len(const fast_iset<N>& a) {
			return a.size();
		}

		template <class T, int N>
		int len(const fast_vector<T, N>& a) {
			return a.size();
		}

		struct vec2 {
			double x;
			double y;

			constexpr vec2() : x(0), y(0) {
			}

			constexpr vec2(double x, double y) : x(x), y(y) {
			}

			vec2 rot(double angle) const {
				double c = cos(angle);
				double s = sin(angle);
				return {x * c - y * s, x * s + y * c};
			}

			constexpr vec2 min(vec2 a) const {
				return {std::min(x, a.x), std::min(y, a.y)};
			}

			constexpr vec2 max(vec2 a) const {
				return {std::max(x, a.x), std::max(y, a.y)};
			}

			constexpr vec2 clamp(vec2 min, vec2 max) const {
				return {std::clamp(x, min.x, max.x), std::clamp(y, min.y, max.y)};
			}

			vec2 abs() const {
				return {std::abs(x), std::abs(y)};
			}

			double len2() const {
				return x * x + y * y;
			}

			double len() const {
				return sqrt(len2());
			}

			// Hodge star operator
			vec2 star() const {
				return {-y, x};
			}

			vec2 normalize() const {
				double l = len2();
				l = l > 0 ? 1.0 / sqrt(l) : 0.0;
				return {x * l, y * l};
			}

			constexpr double dot(vec2 a) const {
				return x * a.x + y * a.y;
			}

			constexpr double cross(vec2 a) const {
				return x * a.y - y * a.x;
			}

			constexpr vec2 operator+() const {
				return {x, y};
			}

			constexpr vec2 operator-() const {
				return {-x, -y};
			}

#define SHR_DEFINE_VEC2_OP(TA, ai, aj, TB, bi, bj, op) \
	constexpr friend vec2 operator op(TA a, TB b) {    \
		return {double(ai op bi), double(aj op bj)};   \
	}
#define SHR_DEFINE_VEC2_OP_EQ(TA, ai, aj, op) \
	constexpr vec2 operator op(TA a) {        \
		x op ai;                              \
		y op aj;                              \
		return *this;                         \
	}
#define SHR_DEFINE_VEC2_OP_CMP(cond, op)                \
	constexpr friend bool operator op(vec2 a, vec2 b) { \
		return cond;                                    \
	}

			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, vec2, b.x, b.y, +)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, vec2, b.x, b.y, -)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, vec2, b.x, b.y, *)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, vec2, b.x, b.y, /)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, double, b, b, +)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, double, b, b, -)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, double, b, b, *)
			SHR_DEFINE_VEC2_OP(vec2, a.x, a.y, double, b, b, /)
			SHR_DEFINE_VEC2_OP(double, a, a, vec2, b.x, b.y, +)
			SHR_DEFINE_VEC2_OP(double, a, a, vec2, b.x, b.y, -)
			SHR_DEFINE_VEC2_OP(double, a, a, vec2, b.x, b.y, *)
			SHR_DEFINE_VEC2_OP(double, a, a, vec2, b.x, b.y, /)
			SHR_DEFINE_VEC2_OP_EQ(vec2, a.x, a.y, +=)
			SHR_DEFINE_VEC2_OP_EQ(vec2, a.x, a.y, -=)
			SHR_DEFINE_VEC2_OP_EQ(vec2, a.x, a.y, *=)
			SHR_DEFINE_VEC2_OP_EQ(vec2, a.x, a.y, /=)
			SHR_DEFINE_VEC2_OP_EQ(double, a, a, +=)
			SHR_DEFINE_VEC2_OP_EQ(double, a, a, -=)
			SHR_DEFINE_VEC2_OP_EQ(double, a, a, *=)
			SHR_DEFINE_VEC2_OP_EQ(double, a, a, /=)
			SHR_DEFINE_VEC2_OP_CMP(a.x == b.x && a.y == b.y, ==)
			SHR_DEFINE_VEC2_OP_CMP(a.x != b.x || a.y != b.y, !=)
			SHR_DEFINE_VEC2_OP_CMP(a.x < b.x || a.x == b.x && a.y < b.y, <)
			SHR_DEFINE_VEC2_OP_CMP(a.x > b.x || a.x == b.x && a.y > b.y, >)
			SHR_DEFINE_VEC2_OP_CMP(a.x <= b.x && a.y <= b.y, <=)
			SHR_DEFINE_VEC2_OP_CMP(a.x >= b.x && a.y >= b.y, >=)

#undef SHR_DEFINE_VEC2_OP
#undef SHR_DEFINE_VEC2_OP_EQ
#undef SHR_DEFINE_VEC2_OP_CMP

			friend ostream& operator<<(ostream& out, vec2 a) {
				out << "(" << a.x << ", " << a.y << ")";
				return out;
			}
		};

	} // namespace ds
	using namespace ds;
} // namespace shr
using namespace shr::basic;
using namespace shr::tos_impl;
using namespace shr::ds;
using namespace shr::random;
using namespace shr::timer;
using namespace shr::tracer;
