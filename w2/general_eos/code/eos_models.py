#!/usr/bin/env python3
"""Thermodynamic EOS models for the W2 general-EOS wave-curve study.

State variables are specific volume v (m^3/kg), temperature T, pressure p.
We use R = 1 for the dimensionless ideal-gas / van der Waals models.
"""
import numpy as np


class EOSBase:
    """Minimal interface used by the wave-curve solvers."""

    def p(self, v, T):
        raise NotImplementedError

    def e(self, v, T):
        raise NotImplementedError

    def h(self, v, T):
        raise NotImplementedError

    def s(self, v, T):
        raise NotImplementedError

    def a(self, v, T):
        raise NotImplementedError

    def gamma(self, v, T):
        raise NotImplementedError

    def T_from_pv(self, p, v):
        raise NotImplementedError

    def stable(self, v, T):
        return np.isfinite(self.p(v, T)) and self.p(v, T) > 0 and self.a(v, T) > 0


class IdealGas(EOSBase):
    def __init__(self, gamma=5.0 / 3.0, R=1.0):
        self.gamma0 = gamma
        self.R = R
        self.cv = R / (gamma - 1.0)
        self.cp = gamma * R / (gamma - 1.0)

    def p(self, v, T):
        return self.R * T / v

    def e(self, v, T):
        return self.cv * T

    def h(self, v, T):
        return self.cp * T

    def s(self, v, T):
        return self.cv * np.log(T) + self.R * np.log(v)

    def a(self, v, T):
        return np.sqrt(self.gamma0 * self.R * T)

    def gamma(self, v, T):
        return 0.5 * (self.gamma0 + 1.0)

    def T_from_pv(self, p, v):
        return p * v / self.R

    def T_from_sv(self, s, v):
        return np.exp((s - self.R * np.log(v)) / self.cv)


class VdW(EOSBase):
    """van der Waals EOS: p = R T/(v-b) - a/v^2, constant cv."""

    def __init__(self, R=1.0, a=3.0, b=1.0, cv=50.0):
        self.R = R
        self.a_vdw = a
        self.b = b
        self.cv = cv
        self.Tc = 8.0 * a / (27.0 * R * b)
        self.vc = 3.0 * b
        self.pc = a / (27.0 * b * b)

    def p(self, v, T):
        if v <= self.b:
            return np.nan
        return self.R * T / (v - self.b) - self.a_vdw / (v * v)

    def e(self, v, T):
        return self.cv * T - self.a_vdw / v

    def h(self, v, T):
        if v <= self.b:
            return np.nan
        return self.cv * T + self.R * T * v / (v - self.b) - 2.0 * self.a_vdw / v

    def s(self, v, T):
        if v <= self.b:
            return np.nan
        return self.cv * np.log(T) + self.R * np.log(v - self.b)

    def a(self, v, T):
        if v <= self.b:
            return np.nan
        bracket = (self.R * T / (v - self.b) ** 2) * (1.0 + self.R / self.cv) - 2.0 * self.a_vdw / (v ** 3)
        if bracket <= 0:
            return np.nan
        return v * np.sqrt(bracket)

    def gamma(self, v, T):
        """Fundamental derivative Gamma = -(v/2) p_vv|_s / p_v|_s.

        Along an isentrope T ~ (v-b)^(-R/cv).
        """
        if v <= self.b:
            return np.nan
        n = self.R / self.cv
        u = v - self.b
        p1 = -self.R * (1.0 + n) * T / u ** 2 + 2.0 * self.a_vdw / v ** 3
        p2 = self.R * (1.0 + n) * (2.0 + n) * T / u ** 3 - 6.0 * self.a_vdw / v ** 4
        if abs(p1) < 1e-300:
            return np.nan
        return -0.5 * v * p2 / p1

    def T_from_pv(self, p, v):
        if v <= self.b:
            return np.nan
        return (p + self.a_vdw / (v * v)) * (v - self.b) / self.R

    def T_from_sv(self, s, v):
        if v <= self.b:
            return np.nan
        return np.exp((s - self.R * np.log(v - self.b)) / self.cv)

    def stable(self, v, T):
        if v <= self.b or T <= 0:
            return False
        pvT = -self.R * T / (v - self.b) ** 2 + 2.0 * self.a_vdw / (v ** 3)
        return pvT < 0.0 and self.p(v, T) > 0.0 and np.isfinite(self.a(v, T))


class CoolPropEOS(EOSBase):
    """CoolProp HEOS wrapper. Used mainly for Gamma maps / BZT state selection."""

    def __init__(self, fluid):
        from CoolProp.CoolProp import PropsSI
        self.fluid = fluid
        self.PropsSI = PropsSI

    def p(self, v, T):
        return self.PropsSI("P", "D", 1.0 / v, "T", T, self.fluid)

    def h(self, v, T):
        return self.PropsSI("H", "D", 1.0 / v, "T", T, self.fluid)

    def s(self, v, T):
        return self.PropsSI("S", "D", 1.0 / v, "T", T, self.fluid)

    def a(self, v, T):
        return self.PropsSI("A", "D", 1.0 / v, "T", T, self.fluid)

    def gamma(self, v, T):
        return self.PropsSI("fundamental_derivative_of_gas_dynamics",
                            "D", 1.0 / v, "T", T, self.fluid)

    def T_from_pv(self, p, v):
        return self.PropsSI("T", "P", p, "D", 1.0 / v, self.fluid)

    def phase(self, v, T):
        return self.PropsSI("Phase", "D", 1.0 / v, "T", T, self.fluid)
